"""Prepare independent observation-only features for the PushT acquisition study."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bounded_memory.environments.pusht.corpora import VERSIONS

RANK = 128
HORIZONS = (6, 12)
BASIS_SEED = 6703


def block_private(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0]))
        if any(p in path.parts for p in ("evaluation_only", "predictors")):
            raise PermissionError("No privileged or legacy artifacts allowed")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(records):
    groups = {}
    for row in records:
        if row["split"] not in ("train", "validation"):
            continue
        if groups.setdefault(row["family_id"], row["split"]) != row["split"]:
            raise ValueError("Family leakage")
    return {k: [row for row in records if row["split"] == k] for k in ("train", "validation")}


def raw(root, features, rows):
    q = np.asarray([r["query_frame"] for r in rows])
    d = np.load(features / (rows[0]["id"] + ".npy"), mmap_mode="r").shape[-1]
    z = np.zeros((len(q), q.max() + max(HORIZONS) + 1, d), np.float32)
    a = np.zeros((len(q), z.shape[1] - 1, 2), np.float32)
    for i, row in enumerate(rows):
        eid = row["id"]
        last = int(q[i]) + max(HORIZONS)
        path = root / "observations" / (eid + ".npz")
        if path != root / row["observations"]:
            raise ValueError("Unexpected observation path")
        with np.load(path, allow_pickle=False) as obs:
            a[i, :last] = obs["actions_normalized"][:last]
        z[i, :last+1] = np.load(features / (eid + ".npy"), allow_pickle=False)[:last+1]
        if i % 500 == 0:
            print("Read", i, "of", len(rows))
    if d != 5120 or not np.isfinite(z).all() or not np.isfinite(a).all():
        raise ValueError("Bad observations")
    return tuple(torch.from_numpy(arr) for arr in (q, z, a))


def fit(q, z):
    valid = torch.arange(z.shape[1])[None, :] <= q[:, None]
    x = z[valid]
    mean = x.mean(0)
    std = x.std(0, unbiased=False) + 1e-6
    x.sub_(mean).div_(std)
    center = x.mean(0)
    x.sub_(center)
    torch.manual_seed(BASIS_SEED)
    _, s, v = torch.pca_lowrank(x, q=RANK, center=False, niter=4)
    proj = v / (s / len(x)**.5).clamp_min(.05)
    print("Ordinary PCA", x.shape, "->", proj.shape)
    del x
    rows = torch.arange(len(q))
    target = (z[rows[:, None], q[:, None] + torch.tensor(HORIZONS)] - z[rows, q][:, None]) / std
    offset = target.mean(0)
    _, _, basis = torch.pca_lowrank((target - offset).flatten(0, 1), q=RANK, center=False, niter=4)
    gram = basis.T @ basis
    if (gram - torch.eye(RANK)).abs().max() > 5e-5:
        raise ValueError("Non-orthogonal output basis")
    return dict(mean=mean, std=std, center=center, proj=proj, offset=offset, basis=basis,
                gram=gram, train_frames=int(valid.sum()))


def transform(q, z, a, b, validation=False):
    p = (z[:, :int(q.max()) + 1].reshape(-1, z.shape[-1]) - b["mean"]).div_(b["std"])
    p = (p.sub_(b["center"]) @ b["proj"]).reshape(len(q), -1, RANK)
    p[torch.arange(p.shape[1])[None, :] > q[:, None]] = 0.
    rows = torch.arange(len(q))
    pack = dict(q=q, p=p, actions=a)
    for tag, t in [("", q)] + ([("_control", q - 20)] if validation else []):
        target = (z[rows[:, None], t[:, None] + torch.tensor(HORIZONS)] - z[rows, t][:, None]) / b["std"]
        diff = target - b["offset"]
        pack["y" + tag] = diff @ b["basis"]
        pack["squared" + tag] = diff.square().sum(-1)
        if validation:
            pack["target" + tag] = target
    return pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", required=True, choices=["v5b", "v5c"])
    args = parser.parse_args()
    sys.addaudithook(block_private)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    start = time.monotonic()
    name = VERSIONS[args.version]["corpus"]
    root = args.source / name
    features = args.source / (name + "-ijepa") / "features"
    index = root / "observation_index.json"
    records = split(json.loads(index.read_text())["records"])
    work = args.work / args.version
    out = args.out / args.version
    for path in [work, out]:
        path.mkdir(exist_ok=True, parents=True)
    inputs = dict(source=name, basis_seed=BASIS_SEED, rank=RANK, horizons=HORIZONS,
                  script=sha(Path(__file__)), index=sha(index), torch=str(torch.__version__),
                  job=os.getenv("SLURM_JOB_ID"), forbidden_access="denied with Python audit hook")
    for key, n in (("train", 2880), ("validation", 96)):
        rows = records[key]
        families = [r["family_id"] for r in rows]
        if len(rows) != n or not np.all(np.unique(families, return_counts=True)[1] == 3):
            raise ValueError("Unexpected family split")
        q, z, a = raw(root, features, rows)
        if key == "train":
            b = fit(q, z)
            torch.save(b, work / "bases.pt")
            inputs["train_frames"] = b["train_frames"]
            inputs["basis_sha256"] = sha(work / "bases.pt")
        packed = transform(q, z, a, b, key == "validation")
        if key == "validation":
            (work / "groups.json").write_text(json.dumps(families))
            unique = {f: [i for i, g in enumerate(families) if g == f] for f in set(families)}
            indices = torch.tensor(list(unique.values()))
            identical = []
            for h in HORIZONS:
                y = z[indices, q[indices] - 20 + h]
                identical.append((y - y[:, :1]).abs().max().item())
            inputs["control_max_sibling_diff"] = identical
        dest = work / (key + ".pt")
        torch.save(packed, dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        inputs[key] = dict(keys=sorted(packed), n=n, families=len(set(families)),
                           q_min=int(q.min()), q_max=int(q.max()), sha256=sha(dest))
        del z, a, packed
        print(key, inputs[key])
    inputs["seconds"] = time.monotonic() - start
    (out / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")


if __name__ == "__main__":
    main()
