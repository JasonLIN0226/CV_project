"""Training-only response dictionaries and two-byte online filters for FetchSlide."""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import combinations
import json
from math import comb
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_controls as C


SEEDS = (17, 29, 43)
LIMIT = 1 << 16


def training_data(train_bins, train_y):
    x, y = np.asarray(train_bins), np.asarray(train_y)
    if (x.ndim != 2 or x.shape[1] != 16 or not len(x) or x.dtype.kind not in "iu"
            or x.min() < 0 or x.max() > 15):
        raise ValueError("Need integer training bins (N, 16), in [0, 15]")
    if (y.ndim != 3 or y.shape[:2] != x.shape or y.shape[2] == 0 or y.dtype.kind not in "buif"
            or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1):
        raise ValueError("Need training success (N, 16, goals), in [0, 1]")
    order = np.lexsort(np.column_stack((x, y.reshape(len(x), -1))).T[::-1])
    return x[order].astype(np.uint8), y[order].astype(np.float64)


def check_state(state, num_codes, token=None):
    if (state.dtype != np.uint16 or state.ndim != 1 or len(state) == 0
            or int(state.max()) >= num_codes):
        raise ValueError("Invalid two-byte code")
    if token is not None and (token.dtype != np.uint8 or token.shape != state.shape):
        raise ValueError("Expected a single calibration byte per trajectory")


@lru_cache(maxsize=1)
def codebook():
    positions = np.array(list(combinations(range(1, 26), 5)), dtype=np.int16)
    counts = (np.diff(positions, axis=1, prepend=0, append=26)-1).astype(np.uint8)
    if len(counts) != comb(25, 5) or len(counts) > LIMIT or not np.all(counts.sum(1) == 20):
        raise RuntimeError("Invalid posterior dictionary")
    counts.setflags(write=False)
    return counts


def encode(p):
    """Round each distribution to 20 votes and rank the resulting stars and bars."""
    if (p.ndim != 2 or p.shape[1] != 6 or not np.isfinite(p).all() or p.min() < 0
            or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-9)):
        raise ValueError("Expected six nonnegative probabilities summing to one")
    scaled = 20*p
    counts = np.floor(scaled).astype(int)
    order = np.argsort(counts-scaled, kind="stable", axis=1)
    bonus = np.arange(6)[None, :] < (20-counts.sum(1))[:, None]
    counts[np.arange(len(p))[:, None], order] += bonus
    bars = counts[:, :5].cumsum(1)+np.arange(1, 6)
    rank = comb(25, 5)-1-sum(np.array([comb(25-int(b), 5-j) for b in col])
                             for j, col in enumerate(bars.T))
    code = rank.astype(np.uint16)
    if not np.array_equal(codebook()[code], counts):
        raise RuntimeError("Posterior coding error")
    return code


class Prototype:
    def __init__(self, bins, success, seed):
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits

        z = np.column_stack((bins/4., success.reshape(len(success), -1)))
        k = min(6, len(np.unique(z, axis=0)))
        with threadpool_limits(limits=1):
            labels = KMeans(n_clusters=k, n_init=16, random_state=int(seed)).fit_predict(z)
        self.prior = np.bincount(labels, minlength=6)/len(bins)
        self.tables = np.zeros((6, *success.shape[1:]))
        self.likelihood = np.empty((256, 6))
        for j in range(6):
            mask = labels == j
            n = mask.sum()
            if n:
                self.tables[j] = success[mask].mean(0)
            observed = bins[mask]+16*np.arange(16)
            self.likelihood[:, j] = (np.bincount(observed.ravel(), minlength=256)+.5)/(n+8)
        self.size = len(codebook())
        self.start = encode(self.prior[None])[0]
        self.metrics = dict(states=self.size, active_prototypes=k, seed=int(seed),
                            dictionary_bytes=codebook().nbytes, shared_array_bytes=(
                                self.tables.nbytes+self.likelihood.nbytes+self.prior.nbytes+codebook().nbytes))

    def initial(self, n):
        return np.full(n, self.start, dtype=np.uint16)

    def step(self, state, token):
        check_state(state, self.size, token)
        prior = .97*(codebook()[state]/20.)+.03*self.prior
        weighted = prior*self.likelihood[token]
        return encode(weighted/weighted.sum(1, keepdims=True))

    def decode(self, state):
        check_state(state, self.size)
        return np.einsum("ij,jag->iag", codebook()[state]/20., self.tables)


def bitmask(valid):
    return int.from_bytes(np.packbits(valid, bitorder="little").tobytes(), "little")


class Support:
    def __init__(self, bins, success, limit=LIMIT):
        if not isinstance(limit, Integral) or not 1 <= limit <= LIMIT:
            raise ValueError("State count outside [1, 65536]")
        self.y = success
        self.width = (len(bins)+7)//8
        groups = [[(int(b), bitmask(speed == b)) for b in np.unique(speed)] for speed in bins.T]
        self.nearest = [tuple(mask for b, mask in sorted(g, key=lambda pair: (abs(pair[0]-obs), pair[0])))
                        for g in groups for obs in range(16)]
        masks = [(1 << len(bins))-1]
        self.index = {masks[0]: 0}
        events = tuple(dict.fromkeys(m for g in groups for _, m in g))
        capped = False
        for old in masks:
            for event in events:
                new = old & event
                if new and new not in self.index:
                    if len(masks) == limit:
                        capped = True
                        break
                    self.index[new] = len(masks)
                    masks.append(new)
            if capped:
                break
        self.masks = tuple(masks)
        self.size = len(masks)
        self.metrics = dict(states=self.size, cap=limit, cap_hit=capped, seed=None,
                            dictionary_bytes=self.size*self.width,
                            shared_array_bytes=self.y.nbytes+(self.size+256)*self.width)

    def initial(self, n):
        return np.zeros(n, dtype=np.uint16)

    def step(self, state, token):
        check_state(state, self.size, token)
        result = np.empty_like(state)
        for i, (code, observation) in enumerate(zip(state, token)):
            old = self.masks[code]
            new = next(old & z for z in self.nearest[observation] if old & z)
            result[i] = self.index.get(new, code)
        return result

    def decode(self, state):
        check_state(state, self.size)
        codes, ids = np.unique(state, return_inverse=True)
        tables = []
        for code in codes:
            packed = self.masks[code].to_bytes(self.width, "little")
            valid = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little", count=len(self.y))
            tables.append(self.y[valid.astype(bool)].mean(0))
        return np.stack(tables)[ids.reshape(-1)]


def fit(train_bins, train_y, dev_x, method="support", seed=17):
    """Fit on profiles and labels from training only. Deployment receives calibration bytes."""
    if method not in ("prototype", "support") or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("Unknown method or invalid seed")
    dev = np.asarray(dev_x)
    if dev.dtype != np.uint8 or dev.ndim != 2 or min(dev.shape) == 0:
        raise ValueError("Need a nonempty (episodes, trials) array of observation bytes")
    start = perf_counter()
    bins, y = training_data(train_bins, train_y)
    model = Support(bins, y) if method == "support" else Prototype(bins, y, seed)
    train_seconds = perf_counter()-start
    start = perf_counter()
    state = model.initial(len(dev))
    for token in dev.T:
        state = model.step(state, token)
    scores = model.decode(state)
    decisions = scores.argmax(1)
    inference_seconds = perf_counter()-start
    if state.nbytes != 2*len(dev) or not np.isfinite(scores).all():
        raise RuntimeError("Invalid state or forecasts")
    return dict(method=method, decisions=decisions, scores=scores, state=state,
                bytes=2, writes=int(dev.size), action_tables=len(dev), train_seconds=train_seconds,
                inference_seconds=inference_seconds, seconds=train_seconds+inference_seconds, **model.metrics)


def predict(train_bins, train_y, dev_x, method="support", seed=17):
    return fit(train_bins, train_y, dev_x, method=method, seed=seed)["scores"]


def _archive(which, split):
    if which not in ("constant", "patches") or split not in ("train", "dev"):
        raise ValueError("Use only the development protocol")
    name = split if which == "constant" else f"patches_{split}"
    meta = C.OUT/(name+".json")
    recorded = json.loads(meta.read_text())
    root = C.F.ROOT/"scripts/evaluate"
    launcher = C.F.sha(root/"physical_fetch_launch.py")
    protocol = C.OUT/("protocol.md" if which == "constant" else "patches.md")
    path = C.F.WORK/(name+".npz")
    if (C.F.sha(path) != recorded["sha256"] or recorded["split"] != split
            or recorded["protocol"] != C.F.sha(protocol)
            or recorded.get("launcher", recorded.get("script")) != launcher
            or (which == "patches" and recorded["source"] != C.F.sha(root/"physical_fetch_patches.py"))):
        raise ValueError("Mismatched bank")
    n = 96 if split == "train" else 48
    with np.load(path, allow_pickle=False) as f:
        data = {key: f[key] for key in ("seed", "dx", "sequence", "success")}
    if (data["dx"].shape != (n, 6, 16) or data["success"].shape != (n, 6, 16, 5)
            or data["sequence"].shape != (n, 16) or not np.all(np.sort(data["sequence"]) == np.arange(16))
            or len(np.unique(data["seed"])) != n or not np.isfinite(data["dx"]).all()):
        raise ValueError("Unexpected bank shape or ordering")
    return data, dict(split=split, families=n, bank_sha=recorded["sha256"], meta_sha=C.F.sha(meta),
                      first_seed=int(data["seed"].min()), last_seed=int(data["seed"].max()))


def _rates(y, actions):
    ids = np.asarray(actions)
    if (ids.shape != (len(y), y.shape[2]) or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= y.shape[1]):
        raise ValueError("Invalid launch decision")
    return np.take_along_axis(y, ids[:, None], axis=1).reshape(-1, 6, y.shape[2]).mean((1, 2))


def _baselines(which, dev, y):
    fixed_file, gru_file = (C.OUT/f"{which}_{k}.json" for k in ("controls", "gru"))
    fixed, gru = (json.loads(p.read_text()) for p in (fixed_file, gru_file))
    if (fixed["source"] != C.F.sha(C.__file__) or fixed["protocol"] != C.F.sha(C.OUT/"controls.md")
            or gru["source"] != C.F.sha(Path(__file__).with_name("physical_fetch_gru_eval.py"))
            or gru["code"] != C.F.sha(C.F.ROOT/"scripts/evaluate/physical_fetch_gru.py")):
        raise ValueError("Baseline code or protocol changed")
    bases = {}
    for k, entry in fixed["methods"].items():
        base = _rates(y, entry["decisions"])
        np.testing.assert_allclose(base, fixed["scores"][k]["families"], rtol=0, atol=1e-12)
        bases[k] = base
    fits = []
    for seed in SEEDS:
        base = _rates(y, gru["fits"][str(seed)]["decisions"])
        np.testing.assert_allclose(base, gru["results"][str(seed)]["families"], rtol=0, atol=1e-12)
        fits.append(base)
    bases["gru"] = np.mean(fits, axis=0)
    np.testing.assert_allclose(bases["gru"], gru["results"]["average"]["families"], rtol=0, atol=1e-12)
    bases["ceiling"] = C.F.info(dev)[1]
    np.testing.assert_allclose(bases["ceiling"], fixed["scores"]["ceiling"]["families"], rtol=0, atol=1e-12)
    best = max(sorted(set(C.simple(C.tokens(dev))) | {"recent", "streaming"}), key=lambda k:bases[k].mean())
    if best != fixed["best_fixed_or_streaming"]:
        raise ValueError("Failed to reproduce strongest baseline")
    return bases, best, dict(controls=C.F.sha(fixed_file), gru=C.F.sha(gru_file))


def run(which):
    import sklearn

    started = perf_counter()
    train, a = _archive(which, "train")
    dev, b = _archive(which, "dev")
    if np.intersect1d(train["seed"], dev["seed"]).size:
        raise ValueError("Repeated family between training and development")
    x = C.F.bins(train).reshape(-1, 16)
    train_y = train["success"].reshape(len(x), 16, 5)
    stream = C.tokens(dev)
    fits = {"support": fit(x, train_y, stream)}
    for s in SEEDS:
        fits[f"prototype_{s}"] = fit(x, train_y, stream, "prototype", s)
    y = dev["success"].reshape(len(stream), 16, 5)
    raw, best, hashes = _baselines(which, dev, y)
    for k, entry in fits.items():
        np.testing.assert_array_equal(entry.pop("scores").argmax(1), entry["decisions"])
        raw[k] = _rates(y, entry["decisions"])
        entry["decisions"] = entry["decisions"].tolist()
        entry["state"] = entry["state"].tolist()
    raw["prototype"] = np.mean([raw[f"prototype_{s}"] for s in SEEDS], axis=0)
    for k in ("prototype", "support"):
        for opponent in ("recent", best, "causal", "full", "gru"):
            raw[k+"_minus_"+opponent] = raw[k]-raw[opponent]
        raw["ceiling_minus_"+k] = raw["ceiling"]-raw[k]
        if np.any(raw["ceiling_minus_"+k] < -1e-12):
            raise RuntimeError("Success exceeds factual ceiling")
    raw["support_minus_prototype"] = raw["support"]-raw["prototype"]
    scores = C.summarize(raw)
    result = dict(surface=which, source=C.F.sha(__file__), launch=C.F.sha(C.F.__file__),
                  protocol=C.F.sha(C.OUT/"filter.md"), inputs=[a, b], archives=hashes,
                  versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
                  bootstrap=dict(seed=191223, draws=20000, families=48, siblings=6, goals=5),
                  fits=fits, best_archived_fixed=best, scores=scores, seconds=perf_counter()-started,
                  excludes_ten_point_gain={k:bool(raw["ceiling_minus_"+k].mean() < .10-1e-12)
                                           for k in ("prototype", "support")})
    for k in ("support", "prototype", "causal", best, "recent", "full", "gru", "ceiling",
              "ceiling_minus_support", "ceiling_minus_prototype"):
        print(which, k, round(scores[k]["mean"]*100, 2), np.round(np.array(scores[k]["ci"])*100, 2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", choices=("constant", "patches", "both"), default="both", nargs="?")
    args = parser.parse_args()
    for k in ("constant", "patches") if args.surface == "both" else (args.surface,):
        output = C.OUT/f"filter_{k}.json"
        if output.exists():
            raise FileExistsError(output)
        payload = json.dumps(run(k), allow_nan=False)+"\n"
        with output.open("x") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
