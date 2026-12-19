"""Replay frozen features and unchanged A6 projection without fitting any parameters."""
import os
from pathlib import Path

import numpy as np
import torch

from bounded_memory.environments.pusht.probe_pusht_cog_features import ENCODER
from bounded_memory.predictors.phase1.encoders import FrozenIJepa
from scripts.evaluate.acquisition_content_control import Study, read, packages, sha, verify
from scripts.prepare_data import acquisition_pusht as P
from scripts.train_scorer import acquisition_pusht as A


def extract():
    run = Study("extract")
    parent = run.previous("collect")
    if "H200" not in torch.cuda.get_device_name():
        raise ValueError("Require the same H200 model for encoding")
    hub = Path(os.environ["HF_HOME"]) / "hub"
    snapshot = hub / ("models--"+ENCODER["repository"].replace("/", "--")) / "snapshots" / ENCODER["revision"]
    runtime = dict(config=ENCODER, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), batch=64,
                   packages=packages(["Pillow", "transformers", "numpy", "torchvision"]),
                   weights={k: sha(snapshot / k) for k in ("model.safetensors", "config.json", "preprocessor_config.json")})
    run.runtime(runtime)
    frozen = FrozenIJepa({**ENCODER, "cache_dir": str(hub), "batch_size": 64}, torch.device("cuda"))
    if (frozen.model.training or any(p.requires_grad for p in frozen.model.parameters())
            or frozen.metadata["resolved_revision"] != ENCODER["revision"]):
        raise ValueError("Unexpected I-JEPA encoder")
    with np.load(run.staged / "raw.npz", allow_pickle=False) as f:
        if set(f.files) != {"q", "rgb", "lengths", "actions"}:
            raise ValueError("Unexpected raw data")
        q = torch.as_tensor(f["q"])
        lengths, rgb, actions = f["lengths"], f["rgb"], f["actions"]
    if len(q) != 96 or sum(lengths) != len(rgb) or sum(lengths)-len(q) != len(actions):
        raise ValueError("Bad trajectory counts")
    z = torch.zeros(len(q), int(q.max())+13, 5120)
    a = torch.zeros(len(q), int(q.max())+12, 2)
    ref = run.scratch / "pusht" / (P.VERSIONS["v5c"]["corpus"]+"-ijepa") / "features"
    first = 0
    for i, length in enumerate(lengths):
        frames = rgb[first:first+length]
        encoded = np.concatenate([frozen.encode(frames[k:k+64]) for k in range(0, len(frames), 64)]).astype(np.float32)
        if encoded.shape != (length, 5120) or not np.isfinite(encoded).all():
            raise ValueError("Invalid encoded trajectory")
        if run.dev:
            old = np.load(ref / f"cog_validation_{i//3:03d}_s{i%3}.npy", allow_pickle=False)
            np.testing.assert_array_equal(encoded, old)
        n = int(q[i])+13
        z[i, :n] = torch.from_numpy(encoded[:n])
        a[i, :n-1] = torch.from_numpy(actions[first-i:first-i+n-1])
        first += length
        if i % 16 == 0:
            print("encoded", i+1, "trajectories", flush=True)
    file = run.staged / "ijepa.pt"
    if file.exists():
        raise FileExistsError(file)
    A.F.atomic_save(dict(q=q, z=z, a=a), file)
    run.save(dict(frames=len(rgb), episodes=len(q), exact_replay=run.dev,
                  parent=sha(run.out / "collect.json"), raw=parent["files"]["raw.npz"]), [file.name])


def project():
    run = Study("encode")
    raw = run.previous("collect")
    parent = run.previous("extract")
    if (sha(run.out / "collect.json") != parent["details"]["parent"]
            or raw["files"]["raw.npz"] != parent["details"]["raw"]):
        raise ValueError("Input provenance mismatch")
    verify(Path(__file__), parent["signature"]["script"])
    torch.set_num_threads(8)
    if int(os.environ["SLURM_CPUS_PER_TASK"]) < 8:
        raise ValueError("Require eight CPU cores for the original projection")
    run.runtime(dict(torch=str(torch.__version__), numpy=np.__version__,
                     capability=torch.backends.cpu.get_cpu_capability(),
                     threads=torch.get_num_threads(), cpu=cpu_model()))
    root = run.work / run.cfg["world_model"] / "v5c"
    bases = root / "bases.pt"
    rehearsal = read(run.original / "development.json")
    verify(bases, rehearsal["hashes"]["bases.pt"])
    b = A.load(bases, "cpu")
    data = A.load(run.staged / "ijepa.pt", "cpu")
    q, z, a = data["q"], data["z"], data["a"]
    if q.shape != (96,) or z.shape != (96, int(q.max())+13, 5120) or a.shape != (96, int(q.max())+12, 2):
        raise ValueError("Unexpected projection inputs")
    pack = P.transform(q, z, a, b, validation=True)
    if run.dev:
        verify(root / "validation.pt", rehearsal["hashes"]["validation.pt"])
        orig = A.load(root / "validation.pt", "cpu")
        if set(pack) != set(orig):
            raise ValueError("Changed projection fields")
        for k in pack:
            torch.testing.assert_close(pack[k], orig[k], rtol=0, atol=0)
    file = run.staged / "features.pt"
    if file.exists():
        raise FileExistsError(file)
    A.F.atomic_save(pack, file)
    run.save(dict(frames=parent["details"]["frames"], episodes=len(q), exact_replay=run.dev, bases=sha(bases),
                  parent=sha(run.out / "extract.json"), inputs=parent["files"]["ijepa.pt"]), [file.name])


def cpu_model():
    return next(row.split(":", 1)[1].strip() for row in Path("/proc/cpuinfo").read_text().splitlines()
                if row.startswith("model name"))


if __name__ == "__main__":
    if os.environ.get("A6_CPU_PROJECT") == "1":
        project()
    else:
        extract()
