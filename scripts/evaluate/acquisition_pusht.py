"""Read-only development diagnostics. Only this post-fit stage can inspect cue timestamps."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_data import acquisition_pusht as P
from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_rounds as C


def pair_eval_inputs(source, version, groups, d, b):
    name = P.VERSIONS[version]["corpus"]
    root = source / name
    feats = source / (name + "-ijepa") / "features"
    records = P.split(json.loads((root / "observation_index.json").read_text())["records"])["validation"]
    if groups != [row["family_id"] for row in records]:
        raise ValueError("Development order changed")
    marks, crop = [], []
    for row in records:
        eid = row["id"]
        meta = json.loads((root / "evaluation_only" / (eid + ".json")).read_text())
        key = meta["marker_frames"]
        marks.append(key)
        crop.append(np.load(feats / (eid + ".npy"), allow_pickle=False)[key].astype(np.float32))
    all_marks = torch.tensor(marks)
    cue = all_marks[:, [0, -1]]
    if not (cue[:, 1] <= d["q"] - 20 - A.R).all():
        raise ValueError("Cue outside eligible history")
    by_family = torch.tensor([[i for i, gid in enumerate(groups) if gid == f] for f in sorted(set(groups))])
    sibling = torch.zeros(len(groups), dtype=torch.long)
    sibling[by_family] = by_family.roll(1, dims=1)
    if not torch.equal(all_marks[sibling], all_marks) or not torch.equal(d["q"][sibling], d["q"]):
        raise ValueError("Siblings do not have matched timestamps")
    z = (torch.from_numpy(np.stack(crop)) - b["mean"]) / b["std"]
    projected = A.select(d["p"], torch.arange(len(groups)), all_marks)
    torch.testing.assert_close(projected, (z - b["center"]) @ b["proj"], atol=1e-4, rtol=1e-4)
    y = d["target"]
    label = y - y[sibling]
    evidence = z - z[sibling]
    obs_basis = b["proj"] / b["proj"].norm(dim=0)
    ctx = A.context(d, torch.arange(len(groups)), d["q"])
    if (ctx - ctx[sibling]).abs().max() > 1e-4:
        raise ValueError("Different recent or planned inputs across siblings")
    signal = dict(
        output_fraction=float((label @ b["basis"]).square().sum() / label.square().sum()),
        observation_fraction=float((evidence @ obs_basis).square().sum() / evidence.square().sum()),
        projected_cue_rms=float((projected - projected[sibling]).square().mean().sqrt()),
        recent_max_difference=float((ctx - ctx[sibling]).abs().max()),
        output_floor=float((label.square().mean() - (label @ b["basis"]).square().sum(-1).mean() / y.shape[-1])/3),
        irreducible_recent=float(label.square().mean()/3))
    return cue, all_marks, sibling, signal


def view(data, control):
    suffix = "_control" if control else ""
    return {**data, "q": data["q"] - (20 if control else 0),
            **{key: data[key + suffix] for key in ("y", "squared", "target")}}


@torch.no_grad()
def score(d, b, baseline, reader, actor, reference, cue, marks, sibling, fixed_path=False):
    t = d["q"]
    rows = torch.arange(len(t))
    idx, mask = A.slot_indices(t, "fifo")
    own = reference if fixed_path else A.streaming(d, rows, actor)
    ctx = A.context(d, rows, t)
    base = baseline(ctx)
    table, calls = A.terminal_table(d, b, baseline, reader)
    table = table.mean(-1)
    n_pairs = (t - A.R + 1)*(t - A.R)//2
    invalid = torch.arange(table.shape[1])[None, :] >= n_pairs[:, None]
    values = {"random": table.sum(1)/n_pairs, "hindsight": table.masked_fill(invalid, torch.inf).amin(1)}
    for key, ids in [("masked", idx), ("fifo", idx), ("common", reference), ("own", own), ("cue", cue)]:
        for swap in ([False, True] if key in ("cue", "common", "own") else [False]):
            valid = torch.zeros_like(mask) if key == "masked" else mask
            x = A.slots(d, sibling if swap else rows, t, ids, valid)
            coeff = base + reader(ctx, x, valid)
            residual = coeff @ b["basis"].T + b["offset"] - d["target"]
            mse = residual.square().mean((1, 2))
            if key != "masked" and not swap:
                torch.testing.assert_close(mse, table[rows, A.F.pair_id(ids[:, 0], ids[:, 1])], atol=5e-5, rtol=0.)
            values[key + ("_sibling" if swap else "")] = mse
    values["stochastic"] = A.risk(actor, d, table, rows, int(t.max()))
    values["hit"] = (marks[:, :, None] == own[:, None, :]).any(2).any(1).float()
    values["common_penalty"] = values["common"] - values["masked"]
    values["cue_penalty"] = values["cue"] - values["masked"]
    values["own_penalty"] = values["own"] - values["masked"]
    return {key: x.tolist() for key, x in values.items()}


@torch.no_grad()
def run(args):
    root = args.work / args.version
    out = args.out / args.version
    groups = json.loads((root / "groups.json").read_text())
    b = A.load(root / "bases.pt", "cpu")
    d = A.load(root / "validation.pt", "cpu")
    cue, marks, sibling, signal = pair_eval_inputs(args.source, args.version, groups, d, b)
    result = dict(job=os.getenv("SLURM_JOB_ID"), variant=args.version, alignment=signal, families=groups,
                  cpu_gpu_disagreements={}, scores={})
    for seed in A.SEEDS:
        dest = root / f"reader_{seed}"
        fit = json.loads((dest / "fit.json").read_text())
        for name, expected in fit["checkpoint_sha256"].items():
            if P.sha(dest / name) != expected:
                raise ValueError("Starting checkpoint changed")
        base, shared, initial = C.restore(dest, "cpu")
        pack = json.loads((out / f"reader_{seed}.json").read_text())
        for key, control in [("terminal", False), ("control", True)]:
            stream = view(d, control)
            reference = torch.tensor(pack[key]["kept"]["A4"])
            cpu = A.streaming(stream, torch.arange(len(groups)), initial)
            result["cpu_gpu_disagreements"][f"{key}_{seed}"] = int((cpu != reference).any(1).sum())
            if args.mode == "diagnose":
                values = score(stream, b, base, shared, initial, reference, cue, marks, sibling, fixed_path=True)
                for name, arm in [("own", "A4"), ("fifo", "A3"), ("random", "A2"), ("masked", "masked"),
                                  ("stochastic", "A4_stochastic")]:
                    np.testing.assert_allclose(values[name], np.mean(pack[key]["mse"][arm], axis=1), atol=5e-5, rtol=0)
                result["scores"].setdefault("A4", {}).setdefault(key, []).append(values)
                full = A.Reader(True).eval()
                full.load_state_dict(A.load(dest / "reader.pt", "cpu")["full"])
                cross = score(stream, b, base, full, initial, reference, cue, marks, sibling, fixed_path=True)
                result["scores"].setdefault("A6_restricted", {}).setdefault(key, []).append(cross)
                print(seed, key, {k: float(np.mean(x)) for k, x in values.items()})
            else:
                for arm in C.ARMS:
                    for r in range(1, C.ROUNDS+1):
                        path = dest / "rounds" / f"{arm}_{r}.pt"
                        saved = A.load(path, "cpu")
                        reader, actor = A.Reader(True).eval(), A.F.R.Scorer().eval()
                        reader.load_state_dict(saved["adapter"])
                        actor.load_state_dict(saved["actor"])
                        values = score(stream, b, base, reader, actor, reference, cue, marks, sibling)
                        label = f"{arm}_{r}"
                        result["scores"].setdefault(label, {}).setdefault(key, []).append(values)
                        print(seed, key, label, float(np.mean(values["own"])))
    path = out / ("diagnostic.json" if args.mode == "diagnose" else "round_scores.json")
    path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False) + "\n")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=["v5b", "v5c"], required=True)
    parser.add_argument("--mode", choices=["diagnose", "score"], required=True)
    run(parser.parse_args())
