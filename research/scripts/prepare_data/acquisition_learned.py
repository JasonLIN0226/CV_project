"""Project six additional training observations for offline PaFu-KV salience labels."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.train_scorer import acquisition_pusht_crossover as X

A, P = X.A, X.P.P


def main(args):
    sys.addaudithook(A.block_private)
    v = ("v5b", "v5c")[args.task]
    root = args.work / X.T.SOURCE / v
    folder = args.work / args.out.name / v
    log = args.out / v
    for path in folder, log:
        path.mkdir(exist_ok=True, parents=True)
    file, receipt = folder / "teacher_frames.pt", log / "teacher_frames.json"
    if file.exists() or receipt.exists():
        raise FileExistsError(file)
    meta = json.loads((args.out.parent / X.T.SOURCE / v / "inputs.json").read_text())
    name = P.VERSIONS[v]["corpus"]
    index = args.source / name / "observation_index.json"
    if (name != meta["source"] or A.sha(index) != meta["index"]
            or A.sha(root / "train.pt") != meta["train"]["sha256"]
            or A.sha(root / "bases.pt") != meta["basis_sha256"]):
        raise ValueError("Changed training corpus")
    entries = [row for row in json.loads(index.read_text())["records"] if row["split"] == "train"]
    b = A.load(root / "bases.pt", "cpu")
    d = A.read_train(root / "train.pt", "cpu")
    q = d["q"]
    if len(entries) != 2880 or [row["query_frame"] for row in entries] != q.tolist():
        raise ValueError("Unexpected training order")
    bank = args.source / (name + "-ijepa") / "features"
    result = torch.empty(len(q), 6, A.RANK)
    worst = 0.
    for rows in torch.arange(len(q)).split(32):
        data = torch.zeros(len(rows), int(q.max())+7, b["mean"].numel())
        for j, r in enumerate(rows.tolist()):
            raw = np.load(bank / (entries[r]["id"] + ".npy"), allow_pickle=False, mmap_mode="r")
            n = int(q[r])+7
            data[j, :n] = torch.from_numpy(raw[:n].copy())
        x = ((data - b["mean"]) / b["std"] - b["center"]) @ b["proj"]
        valid = torch.arange(d["p"].size(1))[None] <= q[rows, None]
        diff = x[:, :valid.size(1)][valid] - d["p"][rows][valid]
        worst = max(worst, float(diff.abs().max()))
        pos = q[rows, None] + torch.arange(1, 7)[None]
        result[rows] = x[torch.arange(len(rows))[:, None], pos]
        at = torch.arange(len(rows))
        target = (data[at, q[rows]+6] - data[at, q[rows]]) / b["std"] - b["offset"][0]
        torch.testing.assert_close(target @ b["basis"], d["y"][rows, 0], atol=2e-4, rtol=1e-5)
    if worst > 2e-4 or not torch.isfinite(result).all():
        raise ValueError(f"Training history projection error {worst}")
    A.F.atomic_save(result, file)
    stats = dict(version=v, split="train", train=meta["train"]["sha256"], basis=meta["basis_sha256"],
                 index=meta["index"], sha256=A.sha(file), code=A.sha(Path(__file__)),
                 shape=list(result.shape), prefix_error=worst, job=os.environ["SLURM_JOB_ID"])
    X.write_json(receipt, stats)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out", "source"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(2), required=True)
    main(parser.parse_args())
