"""Training-only PushT sparse scaling check. No optimization, simulation or quality claim."""
import io
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter

import torch

from scripts.train_scorer import acquisition_sparse_run as run


SOURCE = Path(__file__).resolve()
WORK = Path("build/acquisition_crossover_local_20261212")
OUT = Path("runs/acquisition_sparse_20261214")
VERSION, SEED = "v5b", 17
ACTOR = run.A.SEEDS[SEED]
TAPE_SEED = ACTOR + 51000
LENGTHS = (25, 50, 100, 200, 400)
PATHS, TRIALS = 16, 3
FIRST = run.F.FIRST
CPU = torch.device("cpu")


def serialize(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def deserialize(data):
    return torch.load(io.BytesIO(data), weights_only=True, map_location=CPU)


def inputs():
    root, base, adapter, evidence = run.package(WORK, VERSION, SEED, CPU)
    stream, labels = run.batch(WORK, VERSION, "train", root, base, adapter, CPU)
    assert labels["split"] == "train" and len(stream.stops) == labels["count"] == 2880
    ids = [0, len(stream.stops)-1]
    subset = {k:v[ids] for k, v in stream.d.items()}
    targets = {k:v[ids] for k, v in stream.y.items()}
    basis = {k:stream.b[k] for k in ("mean", "gram")}
    state = dict(d=subset, y=targets, b=basis, base=base.state_dict(), adapter=adapter.state_dict())
    info = dict(version=VERSION, reader_seed=SEED, reader_sha256=evidence["checkpoint_sha256"]["reader.pt"],
                basis_sha256=evidence["bases"], train_sha256=evidence["inputs"], targets_sha256=labels["sha256"],
                rows=ids, recorded_lengths=(subset["q"]-FIRST+1).tolist())
    return serialize(state), info


def repeat(tensor, stops, length):
    """Keep the forced prefix, then cycle over each row's own valid query clocks."""
    idx = torch.arange(length).expand(len(stops), -1)
    period = (stops - FIRST + 1)[:, None]
    position = torch.where(idx < FIRST, idx, FIRST + (idx - FIRST) % period)
    return tensor[torch.arange(len(stops))[:, None], position]


def setup(state, length, deduplicate):
    base, adapter = run.A.Reader(), run.A.Reader(True)
    for net, name in ((base, "base"), (adapter, "adapter")):
        net.load_state_dict(state[name])
        net.eval().requires_grad_(False)
    source = state["d"]
    stops = source["q"]
    last = FIRST + length - 1
    d = dict(q=torch.full_like(stops, last), p=repeat(source["p"], stops, last+1),
             actions=repeat(source["actions"], stops, last+max(run.A.HORIZONS)))
    y = {k:repeat(v, stops, last+1) for k, v in state["y"].items()}
    batch = run.Z.SparseBatch(d, y, state["b"], base, adapter, deduplicate=deduplicate)
    torch.manual_seed(ACTOR)
    policy = run.F.R.Scorer().train()
    rng = torch.Generator().manual_seed(TAPE_SEED)
    tape = torch.rand(max(LENGTHS), len(stops), PATHS, generator=rng)[:length]
    return batch, policy, tape


def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak
    if sys.platform == "linux":
        return peak * 1024
    raise ValueError("Unknown peak RSS units")


def measure(state, length, deduplicate):
    batch, policy, tape = setup(state, length, deduplicate)
    rows = torch.arange(len(batch.stops))
    assert batch.steps == length and len(rows) == 2
    selector_hash = run.X.digest(torch.cat([p.detach().flatten() for p in policy.parameters()]))
    baseline = rss()
    elapsed = []
    reference = None
    for trial in range(TRIALS + 1):
        batch.reset_counts()
        policy.zero_grad(set_to_none=True)
        start = perf_counter()
        objective, risk, logp = batch.estimate(policy, rows, tape)
        (risk.mean(1) + (objective-objective.detach())).mean().backward()
        seconds = perf_counter() - start
        peak = rss()
        grad = torch.cat([p.grad.flatten() for p in policy.parameters()])
        assert all(torch.isfinite(t).all() for t in (risk, logp, grad, objective))
        assert all(p.grad is None for m in (batch.base, batch.adapter) for p in m.parameters())
        assert grad.norm() > 0
        counters = batch.counts.copy()
        assert counters["paths"] == len(rows) * PATHS
        assert counters["active_decisions"] == counters["sampled_queries"] == len(rows)*PATHS*length
        assert counters["base_calls"] == len(rows)*length
        if not deduplicate:
            assert counters["reader_calls"] == counters["sampled_queries"]
        ident = dict(logp=run.X.digest(logp), risk=run.X.digest(risk), gradient=run.X.digest(grad))
        if trial:
            assert (ident, counters) == reference
            elapsed.append(seconds)
        else:
            reference = (ident, counters)
        del objective
    assert selector_hash == run.X.digest(torch.cat([p.detach().flatten() for p in policy.parameters()]))
    info = dict(counts_per_pass=counters, timings_seconds=elapsed, median_seconds=statistics.median(elapsed),
                peak_rss_bytes=peak, before_warmup_peak_rss_bytes=baseline, gradient_finite=True,
                gradient_norm=float(grad.norm()), hashes=ident, selector_sha256=selector_hash,
                tape_sha256=run.X.digest(tape))
    return dict(info=info, gradient=grad, risk=risk)


def child(payload, length, mode):
    args = [sys.executable, "-B", str(SOURCE), "--child", str(length), mode]
    out = subprocess.run(args, input=payload, stdout=subprocess.PIPE, check=True, cwd=run.ROOT)
    return deserialize(out.stdout)


def compare(payload, length, ordinal):
    modes = ["direct", "deduplicated"]
    if ordinal % 2:
        modes.reverse()
    records = {m:child(payload, length, m) for m in modes}
    direct, dedup = (records[m]["info"] for m in ("direct", "deduplicated"))
    assert direct["tape_sha256"] == dedup["tape_sha256"]
    assert direct["selector_sha256"] == dedup["selector_sha256"]
    assert direct["hashes"]["logp"] == dedup["hashes"]["logp"]
    delta = {}
    for field in ("risk", "gradient"):
        x, y = (records[m][field] for m in ("direct", "deduplicated"))
        torch.testing.assert_close(x, y, rtol=1e-4, atol=2e-6)
        delta[field] = float((x-y).abs().max())
    dense = 2*(math.comb(length+3, 3)-1)
    assert dense == 2*sum(math.comb(t+2, 2) for t in range(1, length+1))
    calls = direct["counts_per_pass"]["reader_calls"]
    unique = dedup["counts_per_pass"]["reader_calls"]
    assert 2*length <= unique <= min(calls, dense)
    return dict(decisions=length, episodes=2, direct=direct, deduplicated=dedup, measured_order=modes,
                dense_pairs_once=dense, direct_30_passes=30*calls,
                direct_30_to_dense_once=30*calls/dense, distinct_fraction=unique/calls,
                max_abs_difference=delta)


def render(data):
    def pair(row, key, scale):
        return " / ".join(f"{row[m][key]*scale:,.1f}" for m in ("direct", "deduplicated"))

    rows = []
    for r in data["rows"]:
        direct, dedup = (r[m]["counts_per_pass"]["reader_calls"] for m in ("direct", "deduplicated"))
        rows.append(f'| {r["decisions"]} | {r["dense_pairs_once"]:,} | {direct:,} | {dedup:,} | '
                    f'{r["direct_30_to_dense_once"]:.3f} | {pair(r,"median_seconds",1000)} | '
                    f'{pair(r,"peak_rss_bytes",2**-20)} |')
    worst = max(r["max_abs_difference"]["gradient"] for r in data["rows"])
    ratios = [r["distinct_fraction"] for r in data["rows"]]
    return f"""# PushT sparse memory scaling on repeated tensors

**This measures computation only.** The two training records were repeated to exercise longer memory streams. The synthetic joins break physical continuity. No new trajectories were collected, no weights changed and no validation data were used.

At 50 decisions, 30 direct passes would require 48,000 forecasts for the two streams, slightly more than the 46,850 forecasts in a reusable table. At 400 decisions, 30 direct passes would require only 1.77% of that length's table. Across the five lengths, sharing repeated forecasts removed {1-max(ratios):.1%} to {1-min(ratios):.1%} of calls in one pass. This reduction did not consistently reduce the process memory peak.

| Decisions per stream | All pairs once | Direct per pass | Distinct per pass | 30 direct passes / all pairs once | Time in ms, direct / distinct | Peak RSS in MiB, direct / distinct |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

For two streams and 16 paths each, direct sampling evaluates **32T** post-decision memories per pass. At decision j the feasible memories are pairs among j + 2 past items. The full table contains **2 × (choose(T + 3, 3) − 1)** rows, counted analytically without constructing it. Both sparse modes evaluate the recent backbone on 2T rows. The 30-pass column compares the direct count with a single perfectly reusable table. It is arithmetic, with no assumption that a changing policy would repeat the same fraction of duplicate visits.

Both modes used identical draws and sampled log probabilities. The largest absolute difference in the selector gradient was {worst:.3g}. All gradients were finite and nonzero. Exact duplicates share an episode, query clock and both slot indices. Every path still contributes to the gradient.

## Measurement

- Frozen A6 reader 17, v5b training rows {data['inputs']['rows']} with {data['inputs']['recorded_lengths']} recorded decisions, two historical slots, cold selector seed {ACTOR}, tape seed {TAPE_SEED}. Each length uses a prefix of the same draws. After six initial clocks, projected observations, actions and future labels cycle over each row's valid query clocks. The longer synthetic streams allow greater memory ages than the original episodes.
- Each timing is the median of three single-thread CPU forward and backward calls after one warm-up, using the same batch each time. Each includes sampling, frozen prediction, mixed returns, leave-one-out baseline and backpropagation. Data loading, gradient clearing, optimizer updates and consistency checks are excluded.
- A fresh process measures each length and mode. Its peak resident memory includes Python, PyTorch, the selected tensors, model and allocator overhead. The full training bank stays in the parent process. These measurements cannot establish memory or speed savings over dense execution or H200 performance.

[Protocol](protocol.md) · [Counts, hashes and timings](stress.json) · [Reproduction script](../../scripts/aggregate_results/acquisition_sparse_stress.py)

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_sparse_stress.py
```
"""


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run.guards()
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        state = deserialize(sys.stdin.buffer.read())
        result = measure(state, int(sys.argv[2]), sys.argv[3] == "deduplicated")
        sys.stdout.buffer.write(serialize(result))
        return
    payload, info = inputs()
    results = []
    for index, length in enumerate(LENGTHS):
        row = compare(payload, length, index)
        results.append(row)
        print(length, row["dense_pairs_once"], row["deduplicated"]["counts_per_pass"]["reader_calls"],
              row["max_abs_difference"], flush=True)
    assert len({r["direct"]["selector_sha256"] for r in results}) == 1
    src = [SOURCE, OUT/"protocol.md"] + [Path(m.__file__) for m in (
        run, run.Z, run.X, run.A, run.F, run.F.R, run.X.B, run.X.P)]
    record = dict(inputs=info, paths=PATHS, slots=2, selector_seed=ACTOR, tape_seed=TAPE_SEED,
                  torch=str(torch.__version__), platform=platform.platform(), machine=platform.machine(),
                  python=platform.python_version(), thread_count=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(), warmups=1, repeats=TRIALS,
                  optimizer_steps=0, scope="Synthetic training-input repetition for computational scaling only",
                  rows=results, source={str(p.resolve().relative_to(run.ROOT)):run.A.sha(p) for p in src})
    report = render(record)
    (OUT/"stress.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    (OUT/"stress.md").write_text(report)


if __name__ == "__main__":
    main()
