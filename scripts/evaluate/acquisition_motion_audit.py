"""Post hoc decomposition by development sibling. Never fitted or passed to a selector."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import acquisition_motion as acq
from scripts.evaluate import acquisition_motion as ev


def mse(u):
    return u.square().mean((1, 2))


def components(pred, truth):
    center = (pred[::2]+pred[1::2] - truth[::2]-truth[1::2])*.5
    contrast = (pred[::2]-pred[1::2] - truth[::2]+truth[1::2])*.5
    risk = mse(pred-truth).reshape(-1, 2).mean(1)
    torch.testing.assert_close(mse(center)+mse(contrast), risk, atol=1e-5, rtol=1e-5)
    return torch.stack((risk, mse(center), mse(contrast)), -1).cpu().numpy()


def stats(x):
    rng = np.random.default_rng(912)
    ids = rng.integers(len(x), size=(20000, len(x)))
    return {"mean": x.mean(0).tolist(), "interval": np.quantile(x[ids].mean(1), [.025, .975], axis=0).tolist()}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for opt in ("run", "root", "out", "step2"):
        p.add_argument("--"+opt, type=Path, required=True)
    args = p.parse_args()
    start = time.perf_counter()
    batch, prep, _ = ev.eval_data(args, "cpu")
    rows = torch.arange(len(batch["q"]))
    q = batch["q"]
    ctx = acq.context(batch, rows, q)
    truth = acq.targets(batch, rows, q, "raw")
    xy = acq.targets(batch, rows, q, "xy")
    results, issues = {}, {}
    def add(name, raw):
        results.setdefault(name, []).append(np.concatenate([components(raw, truth),
                                                           components(ev.decode(raw, prep), xy)], 1))
    add("true", truth)
    add("projected_true", ev.reconstruction(acq.targets(batch, rows, q), prep))
    issues.update(context_max=float((ctx[::2]-ctx[1::2]).abs().max()),
                  exact_recent_matches=int((ctx[::2]==ctx[1::2]).all(1).sum()))
    for seed in acq.SEEDS:
        base, empty, shared, actors = ev.load_fixed(args.run, seed, "cpu")
        recent = base(ctx)
        blank = acq.memory(batch, rows, q, torch.full((len(q), 2), -1))
        add("A0", ev.reconstruction(recent, prep))
        add("A_empty", ev.reconstruction(recent+empty(ctx, blank), prep))
        add("masked", ev.reconstruction(recent+shared(ctx, blank), prep))
        slots = ev.primary_slots(batch, actors)
        slots["A6_full"] = ev.fill_archive(q)
        for name, mem in slots.items():
            y = recent + shared(ctx, acq.memory(batch, rows, q, mem))
            add("A4" if name.startswith("A4_") else name, ev.reconstruction(y, prep))
        other = acq.memory(batch, rows ^ 1, q, batch["diagnostic"])
        add("other_sibling", ev.reconstruction(recent+shared(ctx, other), prep))
    pooled = {name: np.mean(vals, axis=0) for name, vals in results.items()}
    pairs = [("A4", "masked"), ("A4", "A_empty"), ("A4", "A3_FIFO"), ("A4", "visual_change"),
             ("A4", "diagnostic_cue"), ("diagnostic_cue", "other_sibling"), ("A6_full", "masked")]
    summary = {"scope": "post hoc decomposition conditioned on development pairs and fixed seeds",
               "coordinates": ["raw", "raw_center", "raw_contrast", "position", "position_center", "position_contrast"],
               "recent_inputs": issues, "raw_contrast_floor_if_equal_context": float(mse((truth[::2]-truth[1::2])*.5).mean()),
               "position_contrast_floor_if_equal_context": float(mse((xy[::2]-xy[1::2])*.5).mean()),
               "means": {k: a.mean(0).tolist() for k, a in pooled.items()},
               "contrasts": {f"{a}_minus_{b}": stats(pooled[a]-pooled[b]) for a, b in pairs},
               "seconds": time.perf_counter()-start}
    np.savez_compressed(args.out / "posthoc_decomposition.npz", **pooled)
    (args.out / "posthoc_decomposition.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary["means"]))


if __name__ == "__main__":
    main()
