"""Development-only comparison under LeWM's unmodified observation stride."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import acquisition_motion as dp
from scripts.train_scorer import independent_lewm as le


def swapped(x, q, pair):
    rows = torch.arange(len(x))
    ages = q[:, None]-pair
    eligible = (rows[:, None]//3 != rows[None]//3) & (q[None] >= ages.amax(1)[:, None])
    available = eligible.any(1)
    choice = torch.rand(eligible.shape, generator=torch.Generator().manual_seed(605))
    other = choice.masked_fill(~eligible, -1).argmax(1)
    times = q[other, None]-ages
    assert (times[available] >= 0).all() and (other[available]//3 != rows[available]//3).all()
    return le.memory(x, other, q[other], times), available


def decomposition(errors):
    groups = errors.double().reshape(32, 3, -1)
    center = groups.mean(1, keepdim=True)
    common = center.square().mean((1, 2))
    difference = (groups-center).square().mean((1, 2))
    torch.testing.assert_close(common+difference, groups.square().mean((1, 2)))
    return torch.stack([common, difference], dim=1).numpy()


def evaluate(batch, model, empty, actors, slot):
    rows = torch.arange(96)
    x = batch["x"]
    q, context, prior, y = le.read(batch, rows, slot)
    slots = {
        "FIFO": q[:, None]-torch.tensor([4, 3]),
        "coverage": torch.stack([q*0, q-3], 1),
        "visual": le.deploy(x, q, None),
        "mask": torch.full((96, 2), -1),
    }
    full = torch.arange(x.shape[1]-3)[None].expand(96, -1)
    slots["full"] = full.masked_fill(full >= (q-2)[:, None], -1)
    table, calls = le.table(batch, model, slot=slot)
    graph = dp.graph_for(table.shape[-1], "cpu")
    residuals = {"A0": prior-y,
                 "empty": prior+empty(context, le.memory(x, rows, q, slots["mask"]))-y}
    for name, indices in slots.items():
        residuals[name] = prior+model(context, le.memory(x, rows, q, indices))-y
    calls += 96*(len(slots)+1)
    fixed = {k: err.square().mean(1) for k, err in residuals.items()}
    fixed["random"] = table.sum((1, 2))/((q-2)*(q-3)/2)
    result, components, paths = {}, {}, {}
    for seed, actor in actors.items():
        pair = le.deploy(x, q, actor)
        paths[seed] = pair.numpy()
        chosen = le.memory(x, rows, q, pair)
        foreign, ok = swapped(x, q, pair)
        e = prior+model(context, chosen)-y
        mismatch = (prior+model(context, foreign)-y).square().mean(1)
        calls += 2*96
        logits = actor(x, graph)
        expected = dp.risk(logits, graph, q+1, table)
        greedy = dp.risk(logits, graph, q+1, table, hard=True)
        torch.testing.assert_close(greedy, e.square().mean(1), atol=1e-6, rtol=1e-5)
        metrics = dict(fixed, A4=greedy, swap=mismatch.masked_fill(~ok, torch.nan), stochastic=expected)
        result[seed] = {k: v.numpy() for k, v in metrics.items()}
        components[seed] = {k: decomposition(err) for k, err in dict(residuals, A4=e).items()}
    return result, components, paths, calls


def interval(values):
    x = values[np.isfinite(values)]
    if len(x) == 0:
        return None
    draw = np.random.default_rng(941).integers(len(x), size=(20000, len(x)))
    lo, hi = np.quantile(x[draw].mean(1), [.025, .975])
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), families=len(x))


def summarize(values, components, exposure):
    scores = {k: np.stack([v[k] for v in values]).astype(np.float64) for k in values[0]}
    scores_f = {k: v.mean(0).reshape(32, 3).mean(1) for k, v in scores.items()}
    comp = {k: np.stack([v[k] for v in components]).mean(0) for k in components[0]}
    comparisons = {f"A4_minus_{k}": interval(scores_f["A4"]-v) for k, v in scores_f.items() if k != "A4"}
    for a, b in [("empty", "A0"), ("random", "empty"), ("FIFO", "empty"), ("mask", "empty")]:
        comparisons[f"{a}_minus_{b}"] = interval(scores_f[a]-scores_f[b])
    comparisons["A4_minus_1.05A0"] = interval(scores_f["A4"]-1.05*scores_f["A0"])
    split = {}
    for name, idx in [("visible", exposure), ("invisible", ~exposure)]:
        split[name] = {k: interval(v[idx]) for k, v in scores_f.items()}
        split[name]["A4_minus_A0"] = interval((scores_f["A4"]-scores_f["A0"])[idx])
    parts = {k: dict(common=interval(v[:, 0]), difference=interval(v[:, 1]),
                     A4_minus_common=interval((comp["A4"]-v)[:, 0]),
                     A4_minus_difference=interval((comp["A4"]-v)[:, 1])) for k, v in comp.items()}
    return {"scores": {k: interval(v) for k, v in scores_f.items()}, "contrasts": comparisons,
            "diagnostic_only": split, "decomposition": parts,
            "swap_missing_episode_seed_cells": int((~np.isfinite(scores["swap"])).sum())}, scores


def latency(batch, model, actor):
    q, ctx, pred, _ = le.read(batch, torch.tensor([0]), 1)
    x = batch["x"][:1, :q.item()+1]
    pair = le.deploy(x, q, actor)
    mem = le.memory(x, torch.tensor([0]), q, pair)
    def duration(fn):
        for _ in range(5):
            fn()
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter()-t0)*1000)
        return float(np.median(times))
    return dict(native_index=q.item(), overflows=q.item()-4, frames_encoded=0,
                adapter_ms=duration(lambda: pred+model(ctx, mem)), selector_episode_ms=duration(lambda: le.deploy(x, q, actor)))


@torch.inference_mode()
def main():
    start = time.perf_counter()
    folder, out = le.paths()
    batch = le.data(folder, "validation", "cpu")
    diagnostic = json.loads((out/"diagnostics.json").read_text())
    n = diagnostic["v5b"]["query_aligned_stride5"]["per_family_distinct_pairs"]
    exposure = np.array(n) > 0
    assert len(exposure) == 32
    logs = {k: [] for k in ["ordinary", "terminal"]}
    comp = {k: [] for k in logs}
    stored, cells, timing = {}, {}, {}
    calls = 0
    for seed in le.SEEDS:
        state = torch.load(folder/f"weights_{seed}.pt", weights_only=True, map_location="cpu")
        def load(cls, weights):
            network = cls()
            network.load_state_dict(weights)
            return dp.freeze(network)
        model = load(le.Adapter, state["shared"])
        empty = load(le.Adapter, state["empty"])
        actors = {s: load(le.Actor, p) for s, p in state["actors"].items()}
        assert tuple(actors) == le.SEEDS
        timing[seed] = latency(batch, model, actors[17])
        for slot, key in enumerate(logs):
            estimates, parts, paths, count = evaluate(batch, model, empty, actors, slot)
            calls += count
            for s in le.SEEDS:
                label = f"r{seed}_s{s}"
                cells.setdefault(label, {})[key] = {k: float(np.nanmean(v)) if np.isfinite(v).any() else None
                                                  for k, v in estimates[s].items()}
                stored[f"{key}_paths_{label}"] = paths[s]
                logs[key].append(estimates[s])
                comp[key].append(parts[s])
        print("checked", seed)
    report = dict(job=os.environ["SLURM_JOB_ID"], timing=timing, seed_means=cells,
                  adapter_calls_excluding_latency=calls, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for key in logs:
        report[key], scores = summarize(logs[key], comp[key], exposure)
        stored.update({key+"_"+k: v for k, v in scores.items()})
        print(key, report[key]["scores"])
    np.savez_compressed(out/"native_outcomes.npz", **stored)
    report["seconds"] = time.perf_counter()-start
    (out/"native_results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
