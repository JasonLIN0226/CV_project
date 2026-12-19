"""Lossless export of the v5c B6 changes relative to the staged A6 inputs."""
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

from scripts.prepare_data import acquisition_crossover_local as S
from scripts.train_scorer import acquisition_delay as D

P, X, A = D.P, D.X, D.A
BASE = "acquisition_delay_20261213"
LOCAL = "acquisition_delay_local_20261213"
VERSION, SEED, ACTOR = D.identity(17)
OUT = S.ROOT / "runs" / LOCAL
REF = S.ROOT / "runs" / BASE
STAGED = S.DATA / BASE / VERSION


def raw(x):
    if x.dtype != torch.float32:
        raise ValueError("Only float32 projections supported")
    return x.numpy().view(np.uint32)


def restore(path, native, meta):
    if P.digest(path) != meta["sha256"] or path.stat().st_size != meta["bytes"]:
        raise ValueError("Changed packed bank")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(native) or set(native) != {"p", "y", "squared"}:
            raise ValueError("Unexpected projections")
        result = {}
        for key, prior in native.items():
            change = archive[key]
            if change.shape != prior.shape or change.dtype != np.uint32:
                raise ValueError("Invalid bits")
            item = torch.from_numpy((change ^ raw(prior)).view(np.float32))
            if X.digest(item) != meta["tensors"][key]:
                raise ValueError(f"Reconstruction mismatch for {key}")
            result[key] = item
    return result


def stage():
    job = os.environ["SLURM_JOB_ID"]
    sys.addaudithook(A.block_private)
    work = Path(os.environ["BM_SCRATCH"]) / "reproduction"
    args = SimpleNamespace(work=work, out=REF)
    OUT.mkdir(parents=True, exist_ok=True)
    STAGED.mkdir(parents=True, exist_ok=True)
    report = OUT / "assets.json"
    if report.exists():
        raise FileExistsError(report)
    d, _, y, source = P.native(args, VERSION, "train", "cpu")
    native = dict(p=d["p"], **y)
    receipt = P.read(REF / VERSION / "train_banks.json")
    if receipt["neutral"] != source or receipt["script"] != P.digest(Path(P.__file__)):
        raise ValueError("Inconsistent original projections")
    training = {}
    for delay in P.DELAYS:
        sample = D.load_bank(args, VERSION, delay, receipt, "cpu")
        path = STAGED / f"bank_{delay}.npz"
        if not path.exists():
            tmp = path.with_suffix(f".{job}.tmp")
            with tmp.open("xb") as stream:
                np.savez_compressed(stream, **{k: raw(sample[k]) ^ raw(v) for k, v in native.items()})
            tmp.replace(path)
        info = dict(source=receipt["banks"][str(delay)], tensors={k: X.digest(v) for k,v in sample.items()},
                    sha256=P.digest(path), bytes=path.stat().st_size)
        restore(path, native, info)
        training[str(delay)] = info
        print(delay, info["bytes"], flush=True)
    postfit = {"bank_long.pt": P.read(REF / VERSION / "validation_banks.json")["banks"]["long"]["sha256"]}
    for key in P.SPLITS:
        postfit[f"diagnostic_{key}.pt"] = P.read(REF / VERSION / f"diagnostic_{key}.json")["sha256"]
    for name, sha in postfit.items():
        src, dst = work / BASE / VERSION / name, STAGED / name
        if P.digest(src) != sha:
            raise ValueError("Changed post-fit asset")
        if not dst.exists():
            tmp = dst.with_suffix(f".{job}.tmp")
            with src.open("rb") as inp, tmp.open("xb") as target:
                shutil.copyfileobj(inp, target)
            tmp.replace(dst)
        if P.digest(dst) != sha:
            raise ValueError("Damaged post-fit copy")
    X.write_json(report, dict(job=job, pack=P.digest(Path(__file__)), training=training, postfit=postfit))


if __name__ == "__main__":
    stage()
