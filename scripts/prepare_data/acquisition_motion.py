"""Build ordinary I-JEPA inputs for development, with no calls to an oracle reader."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch


SPLITS = {"reader": (0, 384), "selector": (384, 512), "dev": (512, 608)}
SPLIT = "fresh_train_20261125"
DIM = 5120
RANK = 128


def split_records(root):
    records = json.loads((root / "dataset/manifest.json").read_text())["records"]
    result, used = {}, set()
    for name, (lo, hi) in SPLITS.items():
        selected = [(x["scene_index"], x["id"]) for x in records if lo <= x["scene_index"] < hi and x["split"] == SPLIT]
        if sorted(k for k, _ in selected) != np.repeat(np.arange(lo, hi), 2).tolist():
            raise ValueError("missing or misgrouped scene pair in " + name)
        ids = [eid for _, eid in sorted(selected)]
        if len(set(ids)) != len(ids) or set(ids).intersection(used):
            raise ValueError("repeated episode")
        result[name] = ids
        used.update(ids)
    return result


def load_one(root, eid):
    if len(eid) != 24 or any(c not in "0123456789abcdef" for c in eid):
        raise ValueError("malformed identifier")
    with np.load(root / "dataset/observations" / SPLIT / f"{eid}.npz", allow_pickle=False) as data:
        q, actions = int(data["query"]), data["actions"].copy()
    with np.load(root / "features/episodes" / f"{eid}.npz", allow_pickle=False) as archive:
        z = archive["features"].copy()
    if z.shape != (q + 7, DIM) or actions.shape != (q + 6, 2) or q < 6:
        raise ValueError("unexpected Motion episode shape")
    if not np.isfinite(z).all() or not np.isfinite(actions).all():
        raise ValueError("nonfinite inputs")
    return torch.from_numpy(z).float(), torch.from_numpy(actions).float(), q


def fit(episodes, rank=RANK):
    x = torch.cat([z[:q+1] for z, _, q in episodes])
    y = torch.cat([torch.cat([z[5+h:q+1+h] for z, _, q in episodes]) for h in (3, 6)])
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / std
    ym = y.mean(0)
    y = y - ym
    proj = torch.pca_lowrank(x, q=rank+16, center=False, niter=5)[2][:, :rank].contiguous()
    basis = torch.pca_lowrank(y, q=rank+16, center=False, niter=5)[2][:, :rank].contiguous()
    xs = (x @ proj).square().mean(0).sqrt().clamp_min(1e-6)
    ys = (y @ basis).square().mean().sqrt().clamp_min(1e-6)
    for matrix in (proj, basis):
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(rank), atol=5e-5, rtol=5e-5)
    return dict(mean=mean, std=std, proj=proj, xs=xs, ym=ym, basis=basis, ys=ys,
                in_rows=len(x), out_rows=len(y))


def pack(episodes, prep, dev=False):
    def pad(values):
        return torch.nn.utils.rnn.pad_sequence(values, batch_first=True)
    obs = pad([z[:q+1] for z, _, q in episodes])
    obs = ((obs - prep["mean"]) / prep["std"] @ prep["proj"]) / prep["xs"]
    y = pad([z for z, _, _ in episodes])
    target = (y - prep["ym"]) @ prep["basis"] / prep["ys"]
    result = {"x": obs, "y": target, "act": pad([a for _, a, _ in episodes]),
              "q": torch.tensor([q for _, _, q in episodes])}
    if dev:
        result["raw"] = y
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = time.perf_counter()
    torch.manual_seed(2718)
    args.run.mkdir(parents=True, exist_ok=True)
    ids = split_records(args.root)
    report = {"input": "individual raw I-JEPA observations", "rank": RANK, "fit": "reader",
              "splits": SPLITS, "seed": 2718, "count": {}, "sha256": {}}
    for name in SPLITS:
        print(f"loading {name}", flush=True)
        episodes = [load_one(args.root, eid) for eid in ids[name]]
        if name == "reader":
            prep = fit(episodes)
            torch.save(prep, args.run / "preprocessing.pt")
            report.update(in_rows=prep["in_rows"], out_rows=prep["out_rows"])
        batch = pack(episodes, prep, dev=name == "dev")
        report["count"][name] = {"keys": sorted(batch), "episodes": len(episodes),
                                 "query_min": int(batch["q"].min()), "query_max": int(batch["q"].max())}
        report["sha256"][name] = hashlib.sha256(" ".join(ids[name]).encode()).hexdigest()
        torch.save(batch, args.run / f"{name}.pt")
        print(report["count"][name], flush=True)
        del episodes, batch
    (args.run / "dev_ids.json").write_text(json.dumps(ids["dev"]))
    report["seconds"] = time.perf_counter() - start
    (args.out / "preprocessing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
