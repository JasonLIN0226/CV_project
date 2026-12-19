"""Build all-query targets in A's frozen ordinary-training PCA coordinates."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_data import acquisition_pusht as P
from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer.optimization_pusht_warm import write_json

SOURCE = "acquisition_pusht_20261212"


def prepare(source, work, out, version, split):
    sys.addaudithook(P.block_private)
    root = work / SOURCE / version
    target = work / out.name / version
    log = out / version
    target.mkdir(parents=True, exist_ok=True)
    log.mkdir(parents=True, exist_ok=True)
    file, receipt = target / f"{split}_clocks.pt", log / f"{split}_clocks.json"
    name = P.VERSIONS[version]["corpus"]
    source_index = source / name / "observation_index.json"
    manifest = json.loads((out.parent / SOURCE / version / "inputs.json").read_text())
    packed = root / f"{split}.pt"
    checks = ((source_index, manifest["index"]), (root / "bases.pt", manifest["basis_sha256"]),
              (packed, manifest[split]["sha256"]))
    if any(P.sha(path) != sha for path, sha in checks):
        raise ValueError("Input manifest mismatch")
    if file.exists() or receipt.exists():
        raise FileExistsError(file)
    rows = P.split(json.loads(source_index.read_text())["records"])[split]
    b = A.load(root / "bases.pt", "cpu")
    d = A.load(packed, "cpu")
    clocks = d["q"]
    if clocks.tolist() != [r["query_frame"] for r in rows] or len(rows) != manifest[split]["n"]:
        raise ValueError("Episode order mismatch")
    bank = source / (name + "-ijepa") / "features"
    first, last = A.F.FIRST, int(clocks.max())
    y = torch.zeros(len(rows), last+1, 2, P.RANK)
    squared = torch.zeros(len(rows), last+1, 2)
    for start in range(0, len(rows), 32):
        sample = rows[start:start+32]
        batch = torch.arange(start, start+len(sample))
        raw = torch.zeros(len(sample), last+1+max(P.HORIZONS), b["mean"].numel())
        for j, r in enumerate(sample):
            z = np.load(bank / (r["id"] + ".npy"), allow_pickle=False)
            n = r["query_frame"] + 1 + max(P.HORIZONS)
            raw[j, :n] = torch.from_numpy(z[:n])
        t = torch.arange(first, last+1)
        diff = (raw[:, t[:, None]+torch.tensor(P.HORIZONS)] - raw[:, t, None]) / b["std"] - b["offset"]
        diff[t[None, :] > clocks[batch, None]] = 0
        y[batch, first:] = diff @ b["basis"]
        squared[batch, first:] = diff.square().sum(-1)
    if not torch.isfinite(y).all() or not torch.isfinite(squared).all():
        raise ValueError("Nonfinite clock labels")
    ix = torch.arange(len(rows))
    for tag, q in [("", clocks)] + ([("_control", clocks-20)] if split == "validation" else []):
        torch.testing.assert_close(y[ix, q], d["y"+tag], atol=2e-4, rtol=1e-5)
        torch.testing.assert_close(squared[ix, q], d["squared"+tag])
    A.F.atomic_save(dict(y=y, squared=squared), file)
    meta = dict(version=version, split=split, first=first, last=last, count=len(rows),
                job=os.environ["SLURM_JOB_ID"], sha256=P.sha(file), input_sha256=P.sha(packed),
                basis_sha256=manifest["basis_sha256"], source_sha256=P.sha(Path(__file__)),
                queries=int((clocks-first+1).sum()))
    write_json(receipt, meta)
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "work", "out"):
        parser.add_argument("--"+path, type=Path, required=True)
    parser.add_argument("--version", choices=("v5b", "v5c"), required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    prepare(**vars(parser.parse_args()))
