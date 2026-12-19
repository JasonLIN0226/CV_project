"""Locate CPU projection differences using only archived training bases and validation vectors."""
import os
import sys

import numpy as np
import torch

from scripts.encode.acquisition_content_replication import P, A, cpu_model
from scripts.evaluate.acquisition_content_control import Study, read, verify


def main():
    if sys.argv[sys.argv.index("--mode")+1] != "validation":
        raise PermissionError("Validation only")
    run = Study("projection_probe_"+os.environ["SLURM_JOB_ID"])
    run.previous("collect")
    root = run.work / run.cfg["world_model"] / "v5c"
    expected = read(run.original / "development.json")["hashes"]
    for key in ("bases.pt", "validation.pt"):
        verify(root / key, expected[key])
    b = A.load(root / "bases.pt", "cpu")
    packed = A.load(root / "validation.pt", "cpu")
    ref = run.scratch / "pusht" / (P.VERSIONS["v5c"]["corpus"]+"-ijepa") / "features"
    q, a = packed["q"], packed["actions"]
    z = torch.zeros(len(q), int(q.max())+13, 5120)
    for i, t in enumerate(q.tolist()):
        original = np.load(ref / f"cog_validation_{i//3:03d}_s{i%3}.npy", allow_pickle=False)
        z[i, :t+13] = torch.from_numpy(original[:t+13])
    metadata = dict(cpu=cpu_model(), node=os.environ["SLURMD_NODENAME"],
                    capability=torch.backends.cpu.get_cpu_capability(), torch=str(torch.__version__))
    run.runtime(metadata)
    checks = {}
    for threads in (4, 8):
        torch.set_num_threads(threads)
        candidate = P.transform(q, z, a, b, validation=True)
        checks[str(threads)] = {key: float((candidate[key]-v).abs().max()) for key, v in packed.items()}
    print(metadata, checks)
    run.save(dict(checks=checks, exact_8=max(checks["8"].values()) == 0), [])
    if max(checks["8"].values()) > 0:
        raise ValueError("Original CPU configuration failed exact replay")


if __name__ == "__main__":
    main()
