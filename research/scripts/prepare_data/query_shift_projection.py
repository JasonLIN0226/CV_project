"""Refit only the PushT output centering and rank-128 basis on all training clocks."""
from copy import copy
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from scripts.prepare_data import acquisition_pusht as P
from scripts.train_scorer import query_shift_common as Q

A = Q.A
FIRST = A.F.FIRST


def changes(bank, records, d, original, old):
    """Gather eligible standardized changes in row-major order. Verify the archived labels."""
    q = d["q"]
    if q.tolist() != [r["query_frame"] for r in records] or int(q.min()) < FIRST:
        raise ValueError("Unexpected episode clocks or order")
    count = int((q-FIRST+1).sum())
    width, dim = int(q.max())+1, old["mean"].numel()
    diff = torch.empty(count, len(A.HORIZONS), dim)
    t = torch.arange(FIRST, width)
    h = torch.tensor(A.HORIZONS)
    ptr, worst, input_error = 0, 0., 0.
    for start in range(0, len(q), 32):
        sample = records[start:start+32]
        rows = torch.arange(start, start+len(sample))
        z = torch.zeros(len(rows), width+max(A.HORIZONS), dim)
        for i, record in enumerate(sample):
            n = record["query_frame"]+1+max(A.HORIZONS)
            frame = np.load(bank/(record["id"]+".npy"), allow_pickle=False)[:n]
            if frame.shape != (n, dim) or not np.isfinite(frame).all():
                raise ValueError("Bad feature sequence")
            z[i, :n] = torch.from_numpy(frame)
        valid = t[None] <= q[rows, None]
        raw = ((z[:, t[:, None]+h] - z[:, t, None])/old["std"])[valid]
        diff[ptr:ptr+len(raw)] = raw
        ptr += len(raw)
        centered = raw-old["offset"]
        projected = centered @ old["basis"]
        reference = original["y"][rows, FIRST:][valid]
        torch.testing.assert_close(projected, reference, atol=2e-4, rtol=1e-5)
        torch.testing.assert_close(centered.square().sum(-1), original["squared"][rows, FIRST:][valid])
        worst = max(worst, float((projected-reference).abs().max()))
        if start == 0:
            observed = torch.arange(width)[None] <= q[rows, None]
            p = ((z[:, :width][observed]-old["mean"])/old["std"]-old["center"]) @ old["proj"]
            observed_p = d["p"][rows][observed]
            torch.testing.assert_close(p, observed_p, atol=2e-4, rtol=1e-5)
            input_error = float((p-observed_p).abs().max())
    if ptr != count:
        raise ValueError("Missing queries")
    return diff, dict(queries=count, max_old_label_error=worst, input_projection_check=input_error)


def refit(diff, old):
    """Each training query contributes once to each horizon. Input features are unchanged."""
    offset = diff.mean(0)
    diff.sub_(offset)
    torch.manual_seed(P.BASIS_SEED)
    _, _, basis = torch.pca_lowrank(diff.flatten(0, 1), q=P.RANK, center=False, niter=4)
    gram = basis.T @ basis
    torch.testing.assert_close(gram, torch.eye(P.RANK), atol=5e-5, rtol=0.)
    return dict(old, offset=offset, basis=basis, gram=gram)


def encode(centered, q, b):
    width = int(q.max())+1
    shape = (len(q), width, len(A.HORIZONS))
    y, squared = torch.zeros(*shape, P.RANK), torch.zeros(shape)
    rows, t = torch.where(torch.arange(FIRST, width)[None] <= q[:, None])
    t += FIRST
    for indices in torch.arange(len(rows)).split(2048):
        delta = centered[indices]
        y[rows[indices], t[indices]] = delta @ b["basis"]
        squared[rows[indices], t[indices]] = delta.square().sum(-1)
    if not torch.isfinite(y).all() or not torch.isfinite(squared).all():
        raise ValueError("Nonfinite projection")
    return dict(y=y, squared=squared)


@torch.inference_mode()
def run(args):
    if args.condition != "allpca" or args.task not in (0, 1):
        raise ValueError("Expected --condition allpca and --task 0 or 1")
    sys.addaudithook(P.block_private)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    start = perf_counter()
    version, _ = Q.TASKS[args.task]
    dest = Q.storage(args)/version/"projection"
    dest.mkdir(parents=True, exist_ok=True)
    source = args.source or args.work.parent/"pusht"
    manifest = Q.read(Q.archive_root(args)/Q.X.T.SOURCE/version/"inputs.json")
    name = P.VERSIONS[version]["corpus"]
    index = source/name/"observation_index.json"
    if P.sha(index) != manifest["index"]:
        raise ValueError("Changed data index")
    records = P.split(Q.read(index)["records"])
    bank = source/(name+"-ijepa")/"features"
    previous = copy(args)
    previous.condition = "final"
    files, audits = {}, {}
    for split in ("train", "validation"):
        d, original, old = Q.inputs(previous, split, "cpu")
        diff, audits[split] = changes(bank, records[split], d, original, old)
        print(version, split, audits[split], flush=True)
        if split == "train":
            fitted = refit(diff, old)
            A.F.atomic_save(fitted, dest/"bases.pt")
            files["bases.pt"] = P.sha(dest/"bases.pt")
        else:
            diff.sub_(fitted["offset"])
        labels = encode(diff, d["q"], fitted)
        file = dest/f"{split}_clocks.pt"
        A.F.atomic_save(labels, file)
        files[file.name] = P.sha(file)
        del labels, diff, original, d
    info = dict(version=version, files=files, fit_split="train", first=FIRST, audits=audits,
                weighting="equal per legal training time and horizon", rank=P.RANK,
                horizons=A.HORIZONS, seed=P.BASIS_SEED, index=manifest["index"],
                original_basis=manifest["basis_sha256"], source=P.sha(Path(__file__)),
                job=os.environ.get("SLURM_JOB_ID"), seconds=perf_counter()-start)
    Q.write_json(dest/"manifest.json", info)
    out = args.out/version
    out.mkdir(parents=True, exist_ok=True)
    Q.write_json(out/"projection.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    parser = Q.parser()
    parser.add_argument("--source", type=Path)
    run(parser.parse_args())
