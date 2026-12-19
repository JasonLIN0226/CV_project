"""Recorded MuJoCo FetchSlide inventories, a frozen world model and physical scoring."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import fetch_controls


# (first fixture, number of fixtures, inventories per fixture)
SPLITS = {"train": (72500, 48, 48), "dev": (73100, 64, 128),
          "neural": (82100, 64, 128), "critic": (82800, 64, 128)}
BOOTSTRAP = {"neural": 190914, "critic": 190916}
OBJECTIVES = ("regret", "mse", "rank", "imitation")


def _rank_error(q, y):
    """Fraction of success/failure pairs ordered incorrectly, charging half for ties."""
    order = np.argsort(q, axis=1, kind="stable")
    changes = np.diff(np.take_along_axis(q, order, 1), axis=1) != 0
    ranks = np.arange(q.shape[1])
    lo = np.maximum.accumulate(np.where(np.pad(changes, ((0, 0), (1, 0)), constant_values=True), ranks, 0), 1)
    hi = np.where(np.pad(changes, ((0, 0), (0, 1)), constant_values=True), ranks, ranks[-1])
    hi = np.minimum.accumulate(hi[:, ::-1], axis=1)[:, ::-1]
    wins = y.sum(1).astype(float)
    comparisons = wins * (q.shape[1] - wins)
    concordant = (np.take_along_axis(y, order, 1) * (lo + hi)).sum(1) / 2 - wins * (wins - 1) / 2
    return np.divide(comparisons - concordant, comparisons, out=np.zeros_like(wins), where=comparisons > 0)


@dataclass(frozen=True)
class Fetch:
    alphabet_size = 32
    tokens: np.ndarray
    outcomes: np.ndarray
    world: np.ndarray
    centers: np.ndarray
    prior: np.ndarray
    fixtures: np.ndarray

    @property
    def symbols(self):
        """Role and measured response. Address is only needed to resolve the load."""
        return (self.tokens % 16 + 16 * (self.tokens >> 7)).astype(np.int64)

    @property
    def features(self):
        codes = self.tokens % 16
        address = (self.tokens >> 4) / 7.5 - 1
        role = 2.0 * (self.tokens >> 7) - 1
        return np.concatenate([np.eye(16)[codes], self.centers[codes],
                               address[..., None], role[..., None]], axis=-1).astype(np.float32)

    def _predict(self, retained):
        grid = np.full(self.tokens.shape, 16, dtype=np.uint8)
        grid[np.arange(len(grid))[:, None], retained >> 4] = retained % 16
        return self.world[grid[:, :8, None], grid[:, None, 8:]].reshape(len(grid), 64)

    def forecast(self, ids):
        """Predict all 8 × 8 loads. IDs are retained stream indices, shared or per row."""
        ids = np.asarray(ids)
        if ids.ndim == 1:
            ids = np.broadcast_to(ids, (len(self.tokens), len(ids)))
        if ids.ndim != 2 or len(ids) != len(self.tokens) or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError("Expected integer item IDs per inventory")
        if (ids < 0).any() or (ids >= 16).any() or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise ValueError("Retained item IDs must be distinct and in [0, 16)")
        return self._predict(np.take_along_axis(self.tokens, ids.astype(np.int64), 1))

    @cached_property
    def full(self):
        return self._predict(self.tokens)

    def _loss(self, q, objective):
        if objective == "imitation":
            return ((q - self.full) ** 2).mean(1)
        if objective == "mse":
            return ((q - self.outcomes) ** 2).mean(1)
        if objective == "rank":
            return _rank_error(q, self.outcomes)
        if objective == "regret":
            return self.outcomes.max(1) - self.outcomes[np.arange(len(q)), q.argmax(1)]
        raise ValueError(f"Unknown objective {objective!r}")

    def costs(self, objective):
        """Only the upper triangle is valid. A pair is evaluated as the final memory."""
        n, length = self.tokens.shape
        result = np.zeros((n, length, length), dtype=np.float32)
        for i, j in combinations(range(length), 2):
            q = self._predict(self.tokens[:, [i, j]])
            result[:, i, j] = self._loss(q, objective)
        return result

    def measure(self, ids):
        q = self.forecast(ids)
        action = q.argmax(1)
        success = self.outcomes[np.arange(len(q)), action].astype(float)
        return dict(action=action, success=success, **{k: self._loss(q, k) for k in OBJECTIVES})


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(root: Path, split: str) -> Fetch:
    root = Path(root)
    if split not in SPLITS:
        raise ValueError(f"Unknown Fetch split {split!r}")
    start, count, repeats = SPLITS[split]
    manifest = json.loads((root / "manifest.json").read_text())
    for name in ["model.npz", f"{split}.npz"]:
        _require(_digest(root / name) == manifest["files"][name], f"Checksum mismatch for {name}")
    with np.load(root / f"{split}.npz", allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    _require(x.dtype == np.uint8 and x.shape == (count * repeats, 16)
             and ((x >> 4) == np.arange(16)).all(), "Invalid token stream")
    _require(y.shape == (len(x), 64) and np.isin(y, [0, 1]).all(), "Invalid physical outcomes")
    with np.load(root / "model.npz", allow_pickle=False) as d:
        return Fetch(x, y, d["world"], d["centers"], d["prior"], np.arange(start, start + count).repeat(repeats))


def _fixture_scores(scores):
    rows = np.asarray(scores, dtype=float)
    if rows.shape[-1:] != (8192,) and rows.shape[-2:] != (64, 128):
        raise ValueError("Expected 64 evaluation fixtures and 128 inventories per fixture")
    return rows.reshape(-1, 64, 128).mean(axis=(0, 2))


def _draws(split):
    return np.random.default_rng(BOOTSTRAP[split]).integers(64, size=(20_000, 64))


def _interval(delta, draws):
    low, high = np.quantile(delta[draws].mean(1), [.025, .975])
    return dict(delta=float(delta.mean()), low=float(low), high=float(high))


def paired(left, right, split="critic"):
    """Average fits and inventories inside each fixture before paired resampling."""
    return _interval(_fixture_scores(left) - _fixture_scores(right), _draws(split))


def _replay(data, archive, name, expected):
    tags = [f"{name}_{seed}" for seed in (17, 29, 43)] if "by_seed" in expected else [name]
    runs = []
    for tag in tags:
        memory = archive[tag + "_memory"]
        ids = memory >> 4
        _require(memory.dtype == np.uint8 and memory.shape == (len(data.tokens), 2)
                 and (ids[:, 0] < ids[:, 1]).all(), f"Invalid retained bytes for {tag}")
        np.testing.assert_array_equal(memory, np.take_along_axis(data.tokens, ids, 1))
        result = data.measure(ids)
        np.testing.assert_array_equal(result.pop("action"), archive[tag + "_action"])
        runs.append(result)
    metrics = {key: float(np.mean([r[key] for r in runs])) for key in runs[0]}
    for key, value in metrics.items():
        np.testing.assert_allclose(value, expected[key], atol=1e-12, rtol=0)
    hits = np.array([r["success"] for r in runs])
    if "by_seed" in expected:
        metrics["by_seed"] = hits.mean(1).tolist()
        np.testing.assert_allclose(metrics["by_seed"], expected["by_seed"])
    return metrics, _fixture_scores(hits), hits.size


def _verify_split(root, split):
    data = load(root, split)
    lock = root / f"{split}_lock.json"
    settings = json.loads(lock.read_text())
    expected = json.loads((root / f"{split}_results.json").read_text())
    _require(_digest(lock) == expected["lock"] and _digest(root / f"{split}.npz") == expected["actions"],
             "Archive or locked design changed")
    _require(settings["bootstrap_seed"] == BOOTSTRAP[split] and settings["draws"] == 20_000, "Wrong sampling plan")
    fits, fixtures, controls = {}, {}, {}
    commands = 0
    with np.load(root / f"{split}.npz", allow_pickle=False) as archive:
        for name, report in expected["fits"].items():
            fits[name], fixtures[name], count = _replay(data, archive, name, report)
            commands += count
            np.testing.assert_allclose(fixtures[name], archive["fixture_" + name])
        for name, mean in expected["controls"].items():
            fixtures[name] = archive["fixture_" + name]
            controls[name] = float(fixtures[name].mean())
            np.testing.assert_allclose(controls[name], mean)
        for name, hits in fetch_controls.evaluate(data).items():
            np.testing.assert_allclose(_fixture_scores(hits), fixtures[name], err_msg=name)
        if "dp_action" in archive:
            ids = fetch_controls.select(data, "dp")
            np.testing.assert_array_equal(np.take_along_axis(data.tokens, ids, 1), archive["dp_memory"])
            np.testing.assert_array_equal(data.measure(ids)["action"], archive["dp_action"])
    draws = _draws(split)
    pairs = expected["paired"] if split == "neural" else {settings["reference"]: expected["paired"]}
    primary, count = {}, 0
    for a, comparisons in pairs.items():
        for b, recorded in comparisons.items():
            stats = _interval(fixtures[a] - fixtures[b], draws)
            for k, v in stats.items():
                np.testing.assert_allclose(v, recorded[k], atol=1e-12, rtol=0)
            if (split == "neural" and [a, b] == settings["primary"]) or (split == "critic" and b in settings["primary"]):
                primary[f"{a} - {b}"] = stats
            count += 1
    return dict(fits=fits, controls=controls, primary=primary, commands_checked=commands, contrasts_checked=count)


def verify(root: Path):
    """Validate the bundled releases without fitting policies or starting MuJoCo."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        _require(_digest(root / name) == expected, f"Checksum mismatch for {name}")
    train = load(root, "train")
    for name, checksum in manifest["cost_arrays"].items():
        _require(sha256(train.costs(name).tobytes()).hexdigest() == checksum, f"Cost mismatch for {name}")
    return {split: _verify_split(root, split) for split in BOOTSTRAP}
