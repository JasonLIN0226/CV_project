"""Frozen PushT forecast controls over every eligible development query on CPU."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

from scripts.aggregate_results import acquisition_crossover_local as local
from scripts.aggregate_results import check_pusht_panels_20261213 as H
from scripts.train_scorer import acquisition_pusht_crossover as X

A, S = X.A, local.S
FIRST = A.F.FIRST
OUT = H.RUNS / "acquisition_clock_controls_20261213"
ARCHIVE = {"A0": "A0", "A-empty": "A-empty", "masked": "masked", "uniform": "reservoir",
           "fifo": "fifo", "first": "first", "spread": "spread", "max_distance": "diversity", "full": "A6"}
ARMS = tuple(ARCHIVE)
TOL = 5e-5


def guard(event, params):
    local.guard(event, params)
    if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(params[0]))
        if path.suffix == ".pt" and path.name not in {"validation.pt", "validation_clocks.pt", "bases.pt", "reader.pt"}:
            raise PermissionError("Only staged validation tensors, basis and frozen world-model weights are allowed")


def collapse(values, q):
    """Average horizons, then average earlier clocks within episode before mixing."""
    H.check(q.ndim == 1 and q.numel() > 0 and q.min() > FIRST and
            tuple(values.shape) == (len(q), int(q.max())-FIRST+1, 2), "per-query losses")
    time_axis = torch.arange(values.shape[1], device=q.device)
    last = q-FIRST
    loss = values.double().mean(-1)
    valid = time_axis[None] <= last[:, None]
    H.check(torch.isfinite(loss[valid]).all() and (loss[valid] >= 0).all(), "finite losses")
    terminal = loss[torch.arange(len(q), device=q.device), last]
    early = loss.masked_fill(time_axis[None] >= last[:, None], 0.).sum(1)/last
    return dict(mixed=(early+terminal)*.5, early=early, terminal=terminal)


def indices(d):
    """The distance rule retains the farthest pair in each three-item overflow."""
    q = d["q"]
    H.check(q.ndim == 1 and q.numel() > 0 and q.min() >= FIRST and q.min() == q.max(), "common clock")
    fifo, _ = A.slot_indices(q, "fifo")
    first = torch.arange(2, device=q.device).expand(len(q), -1)
    far = A.streaming(d, torch.arange(len(q), device=q.device))
    selected = dict(fifo=fifo, first=first, spread=torch.stack((first[:, 0], fifo[:, 1]), 1), max_distance=far)
    for name, pair in selected.items():
        H.check(((0 <= pair[:, 0]) & (pair[:, 0] < pair[:, 1]) & (pair[:, 1] <= q-A.R)).all(), name)
    return selected


@torch.inference_mode()
def clock(d, b, base, empty, adapter):
    """Score one batch at a single clock. Only the scorer receives the future target."""
    inputs = {k: d[k] for k in ("q", "p", "actions")}
    selected = indices(inputs)
    q = d["q"]
    rows = torch.arange(len(q), device=q.device)
    ctx = A.context(inputs, rows, q)
    recent = base(ctx)

    def loss(pred):
        return A.mse(pred, d["y"], d["squared"], b)

    def score(model, idx, mask):
        return loss(recent + model(ctx, A.slots(inputs, rows, q, idx, mask), mask))

    zero = A.slot_indices(q, "empty")
    scores = {"A0": loss(recent), "A-empty": score(empty, *zero), "masked": score(adapter, *zero),
              "full": score(adapter, *A.slot_indices(q, "full"))}
    table, calls = A.terminal_table(d, b, base, adapter)
    count = math.comb(int(q[0])-A.R+1, 2)
    H.check(table.shape == (len(q), count, 2) and calls == len(q)*count, "legal pair coverage")
    scores["uniform"] = table.double().mean(1)
    worst = 0.
    for key, idx in selected.items():
        direct = score(adapter, idx, torch.ones_like(idx, dtype=torch.bool))
        tabulated = table[rows, A.F.pair_id(idx[:, 0], idx[:, 1])]
        torch.testing.assert_close(direct, tabulated, rtol=0, atol=TOL)
        worst = max(worst, float((direct-tabulated).abs().max()))
        scores[key] = tabulated
    H.check(scores.keys() == ARCHIVE.keys(), "control coverage")
    return scores, selected, calls, worst


def load(version, seed):
    root = S.DATA/X.T.SOURCE/version
    origin = root/f"reader_{seed}"
    paths = dict(assets=H.RUNS/S.LOCAL/"assets.json", transfer=H.RUNS/X.W.TRANSFER/version/f"transfer_{seed}.json",
                 crossover=H.BASE/version/f"crossover_{seed}.json", protocol=OUT/"protocol.md",
                 clocks=H.BASE/version/"validation_clocks.json", script=Path(__file__))
    hashes = {k: H.digest(file) for k, file in paths.items()}
    signed, ref = H.read(paths["assets"]), H.read(paths["transfer"])
    H.check(signed["source"] == H.digest(Path(S.__file__)), "staging script")
    files = (root/"validation.pt", root/"groups.json", root/"bases.pt", origin/"fit.json", origin/"reader.pt",
             S.DATA/S.BASE/version/"validation_clocks.pt")
    for file in files:
        item = signed["files"][str(file.relative_to(S.DATA))]
        H.check(item == {"sha256": H.digest(file), "bytes": file.stat().st_size}, file)
        hashes[file.name] = item["sha256"]
    old = H.source(version, seed)
    sig, fit, original = old["fit"]["signature"], ref["fit"], H.read(origin/"fit.json")
    H.check(original["seed"] == fit["seed"] == seed and original["version"] == fit["version"] == version
            and original["source_sha256"] == fit["core"] == H.digest(Path(A.__file__))
            and fit["source"] == H.digest(Path(X.T.__file__)) and fit["readout"] == H.digest(Path(X.T.E.__file__))
            and original["checkpoint_sha256"] == fit["origin"] == sig["origin"]
            and hashes["reader.pt"] == fit["origin"]["reader.pt"] and fit["checkpoints"] == sig["frozen"]
            and fit["bases_sha256"] == original["bases"] == hashes["bases.pt"] == sig["train"]["basis_sha256"]
            and fit["train_sha256"] == original["inputs"] == sig["train"]["input_sha256"]
            and fit["selector"]["seed"] == H.SEEDS[seed], "frozen model and preprocessing identity")
    H.check(H.read(root/"groups.json") == ref["families"] == H.FAMILIES
            and ref["validation_sha256"] == hashes["validation.pt"], "validation order")
    val, basis = (A.load(root/name, "cpu") for name in ("validation.pt", "bases.pt"))
    targets, dev = X.targets(SimpleNamespace(work=S.DATA, out=H.BASE), version, "validation", val, "cpu")
    q = val["q"]
    H.check(dev == old["development"] and q.shape == (96,) and q.min() > FIRST+20
            and (dev["first"], dev["last"], dev["queries"]) == (FIRST, int(q.max()), int((q-FIRST+1).sum()))
            and A.HORIZONS == (6, 12) and A.R == 4 and basis["mean"].numel() == 5120,
            "development clocks")
    H.table(old["validation_tables"])
    for tag, name, t in (("", "terminal", q), ("_control", "control", q-20)):
        H.check(ref[name]["clocks"] == t.tolist(), name)
        for k in ("y", "squared"):
            torch.testing.assert_close(targets[k][torch.arange(len(q)), t], val[k+tag], rtol=1e-5, atol=2e-4)
    weights = A.load(origin/"reader.pt", "cpu")
    models = (A.Reader(), A.Reader(True), A.Reader(True))
    for model, key in zip(models, ("recent", "empty", "full")):
        model.load_state_dict(weights[key], strict=True)
        model.eval().requires_grad_(False)
    return val, targets, basis, models, ref, dev, hashes


def compare(ref, q, values, pairs):
    rows = torch.arange(len(q))
    audit = {}
    for name, t in (("terminal", q), ("control", q-20)):
        item = ref[name]
        H.check(item["clocks"] == t.tolist(), name)
        audit[name] = {}
        for arm, archived in ARCHIVE.items():
            actual = values[arm][rows, t-FIRST].double()
            previous = torch.tensor(item["mse"][archived], dtype=torch.float64)
            torch.testing.assert_close(actual, previous, rtol=0., atol=TOL)
            audit[name][arm] = float((actual-previous).abs().max())
            if arm in pairs:
                torch.testing.assert_close(pairs[arm][rows, t-FIRST], torch.as_tensor(item["kept"][archived]))
    return audit


@torch.inference_mode()
def run(version, seed):
    start = time.perf_counter()
    val, targets, b, models, ref, dev, hashes = load(version, seed)
    q = val["q"]
    shape = (len(q), int(q.max())-FIRST+1, 2)
    values = {k: torch.full(shape, torch.nan, dtype=torch.float64) for k in ARMS}
    pairs = {k: torch.full(shape, -1, dtype=torch.long) for k in ("fifo", "first", "spread", "max_distance")}
    calls = queries = 0
    worst = 0.
    began = time.perf_counter()
    for t in range(FIRST, int(q.max())+1):
        rows = torch.where(q >= t)[0]
        d = dict(q=torch.full_like(rows, t), p=val["p"][rows, :t+1], actions=val["actions"][rows, :t+max(A.HORIZONS)],
                 y=targets["y"][rows, t], squared=targets["squared"][rows, t])
        scores, kept, n, difference = clock(d, b, *models)
        calls += n
        queries += len(rows)
        worst = max(worst, difference)
        for k, score in scores.items():
            values[k][rows, t-FIRST] = score.double()
        for k, idx in kept.items():
            pairs[k][rows, t-FIRST] = idx
    H.check((queries, calls) == (dev["queries"], 1963545), "complete development table")
    audit = compare(ref, q, values, pairs)
    metrics = {k: {metric: x.tolist() for metric, x in collapse(v, q).items()} for k, v in values.items()}
    H.check(H.digest(OUT/"protocol.md") == hashes["protocol"], "unchanged protocol")
    return dict(version=version, seed=seed, families=H.FAMILIES, scores=metrics, hashes=hashes, development=dev,
                clocks=q.tolist(), horizons=A.HORIZONS, first=FIRST, split="validation", queries=queries, pairs=calls,
                checks=dict(max_table_error=worst, per_horizon_replay=audit, matched_pair_ids=2*len(q)*len(pairs)),
                device="cpu", torch=str(torch.__version__), threads=torch.get_num_threads(),
                model_calls=dict(base_examples=2*queries, adapter_examples=calls+7*queries,
                                 table_examples=calls, direct_pair_checks=4*queries),
                simulation_steps=0, training_updates=0, replay_seconds=time.perf_counter()-began,
                seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=H.VERSIONS, required=True)
    parser.add_argument("--seed", type=int, choices=H.SEEDS, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    sys.addaudithook(guard)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output = OUT/args.version/f"controls_{args.seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    result = run(args.version, args.seed)
    payload = json.dumps(result, allow_nan=False)
    with output.open("x") as f:
        f.write(payload+"\n")
    print(output, result["seconds"], result["checks"]["max_table_error"])


if __name__ == "__main__":
    main()
