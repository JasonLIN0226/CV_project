"""Evaluate each coadaptation round with the same frozen A4 inputs and its native selector."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import acquisition_motion as ev
from scripts.prepare_data.acquisition_motion import SPLIT
from scripts.train_scorer import acquisition_motion as acq
from scripts.train_scorer import acquisition_motion_c as study


def score_targets(batch, prep):
    w = prep["basis"].double() * prep["ys"].double()
    mean = prep["ym"].double()
    u = batch["raw"].double() - mean
    return {"gram": w.T @ w, "cross": u @ w, "offset": u.square().sum(-1),
            "proj": w.T @ prep["w"], "bias": mean @ prep["w"] + prep["b"],
            "xy": batch["xy"].double(), "dim": w.shape[0]}


def evaluate(prediction, labels, rows, q):
    z = prediction.double()
    cross = acq.targets(labels, rows, q, "cross")
    offset = acq.targets(labels, rows, q, "offset")
    true_xy = acq.targets(labels, rows, q, "xy")
    raw = ((z @ labels["gram"] - 2*cross)*z).sum(-1) + offset
    position = z @ labels["proj"] + labels["bias"]
    return torch.stack([raw.mean(-1)/labels["dim"], (position-true_xy).square().mean((1, 2))], 1)


def earlier_contexts(batch, short, root, run):
    q = batch["q"]
    rows, clocks = torch.where((torch.arange(int(q.max()), device=q.device)[None] < q[:, None]) &
                               (torch.arange(int(q.max()), device=q.device)[None] >= 5))
    recent_only = torch.zeros(len(q), int(q.max()), dtype=torch.bool, device=q.device)
    pairs = torch.full((len(q), int(q.max()), 2), -1, dtype=torch.long, device=q.device)
    ids = json.loads((run / "dev_ids.json").read_text())
    for r, t in short:
        recent_only[r, t] = True
        with np.load(root / "dataset/evaluation_only" / SPLIT / f"{ids[r]}.npz", allow_pickle=False) as data:
            c = int(data["t_c"])
            valid = np.flatnonzero(data["visible"][:t-3])
            valid = valid[(valid < c) == (t < c)]
            if len(valid) >= 2:
                pairs[r, t] = torch.as_tensor(valid[-2:], device=q.device)
    return rows, clocks, recent_only[rows, clocks], pairs[rows, clocks]


def score_model(batch, labels, base, adapter, fixed, native, earlier):
    q = batch["q"]
    rows = torch.arange(len(q), device=q.device)
    ref = fixed[rows, q]
    slots = native[rows, q]
    ctx = acq.context(batch, rows, q)
    baseline = base(ctx)
    results = {}
    def measure(r, t, mem, inputs, pre):
        forecast = pre + adapter(inputs, mem)
        return evaluate(forecast, labels, r, t)

    def terminal(m, src=None):
        return measure(rows, q, acq.memory(batch, rows if src is None else src, q, m), ctx, baseline)

    blank = torch.full_like(slots, -1)
    results["fixed"] = terminal(ref)
    results["native"] = terminal(slots)
    results["mask"] = terminal(blank)
    results["fifo"] = terminal(q[:, None]-q.new_tensor([5, 4]))
    results["informative"] = terminal(batch["diagnostic"])
    assert torch.equal(q[rows ^ 1], q)
    results["other_sibling"] = terminal(batch["diagnostic"], rows ^ 1)
    full = ev.fill_archive(q)
    i, j = torch.triu_indices(full.shape[1], full.shape[1], 1, device=q.device)
    rr, idx = torch.where(j[None] < (q-3)[:, None])
    uniform = baseline.new_zeros((len(q), 2), dtype=torch.float64)
    for r, h in zip(rr.split(4096), idx.split(4096)):
        pair = torch.stack((i[h], j[h]), 1)
        y = measure(r, q[r], acq.memory(batch, r, q[r], pair), ctx[r], baseline[r])
        uniform.index_add_(0, r, y)
    results["random"] = uniform / (((q-3)*(q-4))[:, None]/2)
    r, clock, brief, good = earlier
    early_ctx = acq.context(batch, r, clock)
    early_base = base(early_ctx)
    def average(values, valid):
        result = torch.zeros(len(q), 2, dtype=values.dtype, device=q.device)
        result.index_add_(0, r[valid], values[valid])
        count = torch.bincount(r[valid], minlength=len(q))[:, None]
        return result / count.double().masked_fill(count == 0, torch.nan)
    early_values = {}
    for key, s in [("mask", blank[r]), ("fixed", fixed[r, clock]), ("native", native[r, clock]), ("older_visible", good)]:
        y = measure(r, clock, acq.memory(batch, r, clock, s), early_ctx, early_base)
        early_values[key] = y
        active = good[:, 0] >= 0
        if key != "older_visible":
            results[key+"_early"] = average(y, torch.ones_like(brief))
            results[key+"_short"] = average(y, brief)
        if key in ("mask", "older_visible"):
            results[key+"_short_visible"] = average(y, active)
    for k in ("fixed", "native"):
        results[k+"_penalty"] = results[k+"_early"]-results["mask_early"]
    results["cue_advantage"] = results["informative"]-results["mask"]
    results["swap_advantage"] = results["informative"]-results["other_sibling"]
    return {k: v.cpu().numpy() for k, v in results.items()}, 6*len(q)+len(rr)+4*len(r)


def means(results):
    def finite_mean(x):
        if not np.isfinite(x).any():
            return None
        return np.nanmean(x, axis=0).tolist()
    return {k: finite_mean(a) for k, a in results.items()}


def interval(x, rng):
    paired = x.reshape(-1, 2, 2).mean(1)
    paired = paired[np.isfinite(paired).all(1)]
    if not len(paired):
        return None
    idx = rng.integers(len(paired), size=(20000, len(paired)))
    quantiles = np.quantile(paired[idx].mean(1), [.025, .975], axis=0)
    return {"mean": paired.mean(0).tolist(), "lo": quantiles[0].tolist(), "hi": quantiles[1].tolist(),
            "families": len(paired)}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for option in ("root", "run", "step2", "out"):
        p.add_argument("--"+option, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    start = acq.now()
    batch, prep, short = ev.eval_data(args, args.device)
    labels = score_targets(batch, prep)
    earlier = earlier_contexts(batch, short, args.root, args.run)
    aggregate, percell = {}, {}
    calls, base_calls = 0, 0
    for seed in acq.SEEDS:
        base, _, old, actors = ev.load_fixed(args.run, seed, args.device)
        for s, actor0 in actors.items():
            cell = f"c_r{seed}_s{s}"
            fixed = study.retained(batch, actor0)
            percell[cell] = {}
            arrays = {}
            for name in ["A4"] + [f"{arm}_{r}" for arm in study.ARMS for r in range(1, study.ROUNDS+1)]:
                if name == "A4":
                    adapter, path = old, fixed
                else:
                    ckpt = torch.load(args.run / cell / f"{name}.pt", map_location="cpu", weights_only=True)
                    adapter = ev.load_model(acq.Residual, ckpt["adapter"], args.device)
                    path = study.retained(batch, ev.load_model(acq.Selector, ckpt["actor"], args.device))
                values, count = score_model(batch, labels, base, adapter, fixed, path, earlier)
                calls += count
                base_calls += len(batch["q"])+len(earlier[0])
                percell[cell][name] = means(values)
                aggregate.setdefault(name, []).append(values)
                arrays.update({f"{name}_{k}": v for k, v in values.items()})
            np.savez_compressed(args.out / f"{cell}_outcomes.npz", **arrays)
            print("scored", cell)
    pooled = {key: {k: np.mean([v[k] for v in vs], axis=0) for k in vs[0]} for key, vs in aggregate.items()}
    rng = np.random.default_rng(702)
    pairs = [("C2_3", "C1_3"), ("C2_3", "C0_3"), ("C1_3", "C0_3"),
             ("C0_3", "A4"), ("C2_reader_3", "A4"), ("C2_3", "C2_reader_3")]
    contrasts = {f"{a}_minus_{b}": {k: interval(pooled[a][k]-pooled[b][k], rng)
                 for k in pooled[a]} for a, b in pairs}
    for k in ("fixed", "native"):
        contrasts["C2_3_minus_C1_3"][k+"_margin"] = interval(
            pooled["C2_3"][k] - 1.01*pooled["C1_3"][k], rng)
    summary = {"columns": ["raw_mse", "position_mse"], "adapter_evaluations": calls,
               "base_evaluations": base_calls, "mean": {k: means(v) for k, v in pooled.items()},
               "per_seed": percell, "paired": contrasts, "seconds": acq.now()-start,
               "short_queries": len(short), "short_older_pair_queries": int((earlier[3][:, 0] >= 0).sum())}
    (args.out / "summary_c.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("C2 minus C1", contrasts["C2_3_minus_C1_3"])


if __name__ == "__main__":
    main()
