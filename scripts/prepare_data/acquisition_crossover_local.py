"""Copy only hash-verified A6 training and development tensors into the existing sync."""
import json
import os
import shutil
import sys
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_pusht_crossover as X

A, W, T = X.A, X.W, X.T
ROOT = Path(__file__).resolve().parents[2]
BASE = "acquisition_crossover_20261212"
LOCAL = "acquisition_crossover_local_20261212"
DATA = ROOT / "build" / LOCAL


def stage():
    work = Path(os.environ["BM_SCRATCH"]) / "reproduction"
    out = ROOT / "runs" / LOCAL
    out.mkdir(exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if (out / "assets.json").exists():
        raise FileExistsError(out / "assets.json")
    records = {}

    def add(path, digest=None):
        key = str(path.relative_to(work))
        checksum = A.sha(path)
        if digest and checksum != digest:
            raise ValueError(key)
        dst = DATA / key
        dst.parent.mkdir(exist_ok=True, parents=True)
        if not dst.exists():
            with path.open("rb") as src, dst.open("xb") as target:
                shutil.copyfileobj(src, target, length=1048576)
        if A.sha(dst) != checksum:
            raise ValueError("Staging disagreement at "+key)
        records[key] = dict(sha256=checksum, bytes=dst.stat().st_size)

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0]))
            if any(k in p.parts for k in ("observations", "evaluation", "evaluation_only")) or p.name.startswith(
                    ("cog_evaluation", "observation_index")):
                raise PermissionError("Only sanitized tensors and fit logs are eligible")
    sys.addaudithook(guard)
    for version in ("v5b", "v5c"):
        root = work / T.SOURCE / version
        signed = json.loads((ROOT / "runs" / T.SOURCE / version / "inputs.json").read_text())
        add(root / "bases.pt", signed["basis_sha256"])
        groups = json.loads((root / "groups.json").read_text())
        if len(groups) != 96 or len(set(groups)) != 32 or not all(x.startswith("cog_validation_") for x in groups):
            raise ValueError("Unexpected validation groups")
        add(root / "groups.json")
        for split in ("train", "validation"):
            add(root / f"{split}.pt", signed[split]["sha256"])
            meta = json.loads((ROOT / "runs" / BASE / version / f"{split}_clocks.json").read_text())
            if meta["input_sha256"] != signed[split]["sha256"] or meta["basis_sha256"] != signed["basis_sha256"]:
                raise ValueError("Inconsistent all-clock dependencies")
            add(work / BASE / version / f"{split}_clocks.pt", meta["sha256"])
    for version, seed in W.TASKS:
        prior = W.restore(work, version, seed, torch.device("cpu"))[-1]
        signed = json.loads((ROOT / "runs" / W.TRANSFER / version / f"transfer_{seed}.json").read_text())
        if prior != signed["fit"] or signed["families"] != json.loads((work / T.SOURCE / version / "groups.json").read_text()):
            raise ValueError("Mismatched fit or development ordering")
        for study, hashes, names in [(T.SOURCE, prior["origin"], {"selector.pt", "terminal.pt", "reader.pt"}),
                                     (W.TRANSFER+"_retry1", prior["checkpoints"], {"selector.pt", "terminal.pt"})]:
            if set(hashes) != names:
                raise ValueError("Unrecognized files")
            folder = work / study / version / f"reader_{seed}"
            add(folder / "fit.json")
            for name, digest in hashes.items():
                add(folder / name, digest)
        print("Verified", version, seed, sum(x["bytes"] for x in records.values()), flush=True)
    X.write_json(out / "assets.json", dict(job=os.environ["SLURM_JOB_ID"], source=A.sha(Path(__file__)),
                                           files=records, bytes=sum(x["bytes"] for x in records.values())))


if __name__ == "__main__":
    stage()
