"""Reproject display-timing interventions through the frozen ordinary training basis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from scripts.prepare_data import acquisition_pusht as P
from scripts.train_scorer import acquisition_pusht_crossover as X
from scripts.train_scorer.optimization_pusht_delay import schedule

A, F = X.A, X.F
HISTORICAL = "optimization_pusht_20261212"
NEUTRAL = "acquisition_crossover_20261212"
VARIANTS = ("v5b", "v5c")
DELAYS = tuple(sorted(set(schedule("increasing")) - {0}))
SPLITS = ("train", "validation")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else P.sha(path)


def read(path):
    return json.loads(path.read_text())


def native(args, version, split, device):
    root = args.work / X.T.SOURCE / version
    d = A.load(root / f"{split}.pt", device)
    b = A.load(root / "bases.pt", device)
    a = SimpleNamespace(work=args.work, out=args.out.parent / NEUTRAL)
    y, meta = X.targets(a, version, split, d, device)
    return d, b, y, meta


def check_positions(q, indices, delays):
    if indices.shape != (len(q), 1+len(delays), 3) or (indices < 0).any():
        raise ValueError("Unexpected display edits")
    if not (indices.diff(dim=-1) == 1).all() or not (q-4-indices[:, 0, -1] > max(DELAYS)).all():
        raise ValueError("Need consecutive displays and longer original delays")
    for j, delay in enumerate(delays, 1):
        expected = q-4-delay if delay != "long" else torch.full_like(q, 2)
        if not torch.equal(indices[:, j, -1], expected):
            raise ValueError("Unexpected display clock")


def project(z, q, b, end):
    t = torch.arange(F.FIRST, end + 1)
    p = ((z[:, :end+1]-b["mean"])/b["std"]-b["center"]) @ b["proj"]
    p[torch.arange(end+1)[None] > q[:, None]] = 0.
    diff = (z[:, t[:, None]+torch.tensor(P.HORIZONS)]-z[:, t, None])/b["std"]-b["offset"]
    diff[t[None] > q[:, None]] = 0.
    y = z.new_zeros((len(z), end+1, 2, b["basis"].shape[1]))
    squared = z.new_zeros((len(z), end+1, 2))
    y[:, t] = diff @ b["basis"]
    squared[:, t] = diff.square().sum(-1)
    return dict(p=p, y=y, squared=squared)


def edit(z, q, b, positions, replacements, prior):
    end = prior["p"].shape[1] - 1
    rows = torch.arange(len(q))[:, None]
    modified = z.clone()
    for j in range(2):
        modified[rows, positions[:, j]] = replacements[:, j]
    suffix = q[:, None] + torch.arange(1-A.R, max(P.HORIZONS)+1)
    if not torch.equal(z[rows, suffix], modified[rows, suffix]):
        raise ValueError("Altered recent context or final outcome")
    touched = torch.zeros(z.shape[:2], dtype=torch.bool)
    touched[rows, positions.flatten(1)] = True
    target = touched[:, :end+1].clone()
    for h in P.HORIZONS:
        target |= touched[:, h:h+end+1]
    sample = project(modified, q, b, end)
    for key, item in sample.items():
        changed = touched[:, :end+1] if key == "p" else target
        item[~changed] = prior[key][~changed]
        if not torch.isfinite(item).all():
            raise ValueError("Non-finite projected observations")
    return sample


def prepare(args):
    sys.addaudithook(P.block_private)
    start = time.monotonic()
    version, split = VARIANTS[args.task % 2], SPLITS[args.task // 2]
    delays = DELAYS if split == "train" else ("long",)
    folder = args.work / args.out.name / version
    logs = args.out / version
    for path in (folder, logs):
        path.mkdir(parents=True, exist_ok=True)
    receipt = logs / f"{split}_banks.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    raw = args.work / HISTORICAL / version
    old = args.out.parent / HISTORICAL / version
    records = read(args.out.parent / X.T.SOURCE / version / "inputs.json")
    index = args.source / records["source"] / "observation_index.json"
    if P.sha(index) != records["index"] or records["source"] != P.VERSIONS[version]["corpus"]:
        raise ValueError("Wrong input index")
    items = P.split(read(index)["records"])[split]
    episodes = [r["id"] for r in items]
    groups = [r["family_id"] for r in items]
    n = len(items)
    if n != records[split]["n"] or len(set(episodes)) != n or len(set(groups)) != n//3:
        raise ValueError("Incorrect family split")
    if any(len(set(groups[i:i+3])) != 1 for i in range(0, n, 3)):
        raise ValueError("Unmatched siblings")
    d, b, y, info = native(args, version, split, "cpu")
    q, end = d["q"], int(d["q"].max())
    assert q.tolist() == [r["query_frame"] for r in items]
    assert records["basis_sha256"] == info["basis_sha256"]
    assert records[split]["sha256"] == info["input_sha256"]
    prior = dict(p=d["p"], **y)
    replay = read(old / "delay_replay.json")
    encoding = read(old / "delay_encoding.json")
    historical = replay["splits"][split]
    expected = n * (1+len(delays)) * 3
    if (replay["variant"] != version or encoding["variant"] != version or tuple(replay["delays"]) != DELAYS
            or historical["matched_original_rgb"] != n or historical["matched_actions"] != n
            or historical["matched_suffixes"] != n*len(delays) or historical["frame_encodings"] != expected
            or encoding["splits"][split]["encodings"] != expected or encoding["max_abs"] != 0
            or encoding["config"]["revision"] != "f157467ea509bc356ff9f61fd3c0d840eec5e04e"):
        raise ValueError("Invalid simulator replay or encoding receipts")
    changed = raw / f"delay_features_{split}.npz"
    input_rgb = raw / f"delay_replay_{split}.npz"
    with np.load(changed, allow_pickle=False) as data, np.load(input_rgb, allow_pickle=False) as rgb:
        for name in ("clocks", "index", "id"):
            np.testing.assert_array_equal(data[name], rgb[name])
        if data["id"].tolist() != episodes or data["clocks"][:, 1].tolist() != q.tolist():
            raise ValueError("Mismatched replay ordering")
        pos = torch.from_numpy(data["index"]).long()
        shifted = torch.from_numpy(data["z"])
        check_positions(q, pos, delays)
        if shifted.shape != (*pos.shape, len(b["std"])) or not torch.isfinite(shifted).all():
            raise ValueError("Malformed edits")
        if (q-4-pos[:, 0, -1]).tolist() != data["clocks"][:, 0].tolist():
            raise ValueError("Wrong native delay")
        if not torch.equal(pos, pos[::3].repeat_interleave(3, 0)):
            raise ValueError("Unpaired display times")
    outputs = {k: {field: torch.empty_like(t) for field, t in prior.items()} for k in delays}
    maxima = {key: 0. for key in prior}
    archive = args.source / (records["source"]+"-ijepa") / "features"
    for first in range(0, n, 32):
        ix = slice(first, min(first+32, n))
        z = torch.zeros(len(q[ix]), end+max(P.HORIZONS)+1, len(b["mean"]))
        for j, name in enumerate(episodes[ix]):
            count = int(q[ix][j]) + max(P.HORIZONS) + 1
            z[j, :count] = torch.from_numpy(np.load(archive/(name+".npy"), allow_pickle=False)[:count])
        subset = {field: t[ix] for field, t in prior.items()}
        before = project(z, q[ix], b, end)
        for field, item in before.items():
            torch.testing.assert_close(item, subset[field], atol=2e-4, rtol=1e-5)
            maxima[field] = max(maxima[field], float((item-subset[field]).abs().max()))
        for j, delay in enumerate(delays, 1):
            after = edit(z, q[ix], b, pos[ix][:, [0, j]], shifted[ix][:, [0, j]], subset)
            for key, item in after.items():
                outputs[delay][key][ix] = item
        if first % 320 == 0:
            print("Projected", version, split, first, time.monotonic()-start)
    saved = {}
    for delay, record in outputs.items():
        path = folder / f"bank_{delay}.pt"
        F.atomic_save(record, path)
        saved[str(delay)] = dict(sha256=digest(path), bytes=path.stat().st_size)
    diag = folder / f"diagnostic_{split}.pt"
    F.atomic_save(dict(groups=groups, q=q, native=pos[:,0].clone()), diag)
    X.write_json(logs/f"diagnostic_{split}.json", dict(sha256=digest(diag)))
    result = dict(version=version, split=split, count=n, neutral=info, job=os.environ["SLURM_JOB_ID"],
                  script=digest(Path(__file__)), replay_job=replay["job"], encoder_job=encoding["job"],
                  replay=historical, encoding=encoding["splits"][split], rgb_sha256=digest(input_rgb),
                  edits_sha256=digest(changed), banks=saved, reproject_errors=maxima, seconds=time.monotonic()-start)
    X.write_json(receipt, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "work", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(4), required=True)
    prepare(parser.parse_args())
