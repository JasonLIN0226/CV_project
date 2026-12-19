"""Read the original LeWM training archive and recover only its action normalization."""
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import zstandard
from huggingface_hub import HfApi, hf_hub_download

REPO = "quentinll/lewm-pusht"
ARCHIVE = "pusht_expert_train.h5.zst"
SHA = "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"


def action_stats(f):
    schema = {k: [list(v.shape), str(v.dtype)] for k, v in f.items() if isinstance(v, h5py.Dataset)}
    print("Native schema", schema)
    a = f["action"][:]
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("unknown action interface")
    valid = torch.from_numpy(a)
    valid = valid[~torch.isnan(valid).any(1)]
    assert valid.isfinite().all() and len(valid) > 10000
    result = dict(shape=list(a.shape), finite_count=len(valid), dtype=str(a.dtype),
                  mean=valid.mean(0).tolist(), std=valid.std(0).tolist(),
                  low=valid.min(0).values.tolist(), high=valid.max(0).values.tolist(),
                  action_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                  torch=str(torch.__version__), schema=schema)
    for key in ["state", "proprio", "episode", "episode_idx", "step", "action"]:
        if key in f and np.prod(f[key].shape[1:]) <= 8:
            print("source", key, f[key][:6])
    return result


def main():
    start = time.perf_counter()
    work = Path(os.environ["BM_SCRATCH"]) / "reproduction/independent_lewm_20261212"
    out = Path(os.environ["BM_REPO"]) / "runs/independent_lewm_20261212"
    work.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=False)
    meta = api.dataset_info(REPO, files_metadata=True)
    info = next(x for x in meta.siblings if x.rfilename == ARCHIVE)
    assert info.lfs.sha256 == SHA
    report = {"repository": REPO, "revision": meta.sha, "archive": ARCHIVE, "sha256": SHA,
              "bytes": info.size, "job": os.environ["SLURM_JOB_ID"]}
    print(report)
    if shutil.disk_usage(work).free < info.size * 2:
        raise OSError("Insufficient scratch space")
    path = Path(hf_hub_download(REPO, ARCHIVE, repo_type="dataset", revision=meta.sha, token=False,
                                cache_dir=work / "hf"))
    digest = hashlib.sha256()
    print("download complete", time.perf_counter()-start)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**24), b""):
            digest.update(chunk)
    assert path.stat().st_size == info.size and digest.hexdigest() == SHA
    print("verified training archive", time.perf_counter()-start)
    report["verified_seconds"] = time.perf_counter()-start
    temp = Path(os.environ.get("SLURM_TMPDIR", "/tmp"))
    if not temp.exists() or shutil.disk_usage(temp).free < 175*2**30:
        temp = work
    with tempfile.TemporaryDirectory(prefix="lewm-", dir=temp) as tmp:
        dest = Path(tmp) / "train.h5"
        with path.open("rb") as src, dest.open("wb") as dst:
            with zstandard.ZstdDecompressor().stream_reader(src) as data:
                shutil.copyfileobj(data, dst, length=2**23)
        print("decompressed", dest.stat().st_size, time.perf_counter()-start)
        with h5py.File(dest, "r") as f:
            report.update(action_stats(f))
    report["seconds"] = time.perf_counter()-start
    print("Action stats", report)
    (out/"normalization.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
