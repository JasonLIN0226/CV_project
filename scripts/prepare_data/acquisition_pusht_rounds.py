"""Recover the additional earlier target without any privileged inputs."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_data import acquisition_pusht as P


def prepare(source, work, out, version):
    sys.addaudithook(P.block_private)
    work = work / version
    name = P.VERSIONS[version]["corpus"]
    source_index = source / name / "observation_index.json"
    manifest = json.loads((out / version / "inputs.json").read_text())
    if P.sha(source_index) != manifest["index"] or P.sha(work / "bases.pt") != manifest["basis_sha256"]:
        raise ValueError("A inputs have changed")
    rows = P.split(json.loads(source_index.read_text())["records"])["train"]
    b = torch.load(work / "bases.pt", weights_only=True)
    clocks = torch.load(work / "train.pt", weights_only=True)["q"]
    if clocks.tolist() != [r["query_frame"] for r in rows]:
        raise ValueError("Training order mismatch")
    bank = source / (name + "-ijepa") / "features"
    sample = []
    for r in rows:
        q = r["query_frame"] - 20
        z = np.load(bank / (r["id"] + ".npy"), allow_pickle=False)
        sample.append(z[[q, q + 6, q + 12]].astype(np.float32))
    sample = torch.from_numpy(np.stack(sample))
    target = (sample[:, 1:] - sample[:, :1]) / b["std"] - b["offset"]
    stage = work / "early.tmp"
    torch.save(dict(y=target @ b["basis"], squared=target.square().sum(-1)), stage)
    stage.replace(work / "early.pt")
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["family_id"], []).append(i)
    families = sample[torch.tensor(list(groups.values()))]
    max_difference = (families[:, :, 1:] - families[:, :1, 1:]).abs().max().item()
    audit = dict(episodes=len(rows), variant=version, job=os.environ.get("SLURM_JOB_ID"),
                 max_sibling_difference=max_difference, sha256=P.sha(work / "early.pt"))
    print(audit)
    (out / version / "early_check.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=["v5b", "v5c"], required=True)
    prepare(**vars(parser.parse_args()))
