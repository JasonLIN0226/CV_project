"""Build the validation-only native LeWM interface without simulator state."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import transformers

from bounded_memory.environments.pusht.corpora import VERSIONS
from scripts.evaluate.independent_lewm_model import load, sanity


def command_stream(absolute):
    x = absolute[0].astype(np.float64)
    v = np.zeros(2)
    relative, trace = [], []
    for target in absolute:
        trace.append(x.copy())
        relative.append((target-x)/100.)
        for _ in range(10):
            v += .01*(100.*(target-x)-20.*v)
            x += .01*v
    return np.asarray(relative, np.float32), np.asarray(trace)


def prepare(root, work, version):
    manifest = root/"observation_index.json"
    records = json.loads(manifest.read_text())["records"]
    data = [r for r in records if r["split"] == "validation"]
    data.sort(key=lambda r: (r["environment_seed"], r["id"]))
    fam = np.array([r["environment_seed"] for r in data])
    assert len(data) == 96 and np.unique(fam).size == 32 and (fam.reshape(32, 3) == fam[::3, None]).all()
    assert not set(fam).intersection(r["environment_seed"] for r in records if r["split"] != "validation")
    rgb, blocks, checks = [], [], []
    for row in data:
        f = root/"observations"/(row["id"]+".npz")
        assert f == root/row["observations"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == row["observations_sha256"]
        q = row["query_frame"]
        with np.load(f, allow_pickle=False) as stream:
            frames = stream["rgb"][q-15:q+11:5]
            absolute = stream["actions_absolute"][:q+10]
        assert frames.shape == (6, 96, 96, 3) and frames.dtype == np.uint8
        assert q >= 15 and absolute.shape == (q+10, 2)
        relative, trace = command_stream(absolute)
        rgb.append(frames)
        blocks.append(relative[q-15:].reshape(5, 5, 2))
        checks.append(trace[q-15:])
    actions = np.stack(blocks)
    assert np.isfinite(actions).all() and np.abs(actions).max() <= 1
    assert (actions.reshape(32, 3, 5, 5, 2) == actions[::3, None]).all()
    np.savez_compressed(work/(version+"_dev.npz"), rgb=np.stack(rgb), actions=actions)
    np.savez_compressed(work/(version+"_check.npz"), trace=np.stack(checks), family=fam,
                        q=np.array([r["query_frame"] for r in data]), ids=np.array([r["id"] for r in data]))
    return {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "families": 32, "episodes": 96, "shape": list(actions.shape),
            "action_component_abs_max": float(np.abs(actions).max()), "split": "validation"}


def verify(root, work, version):
    with np.load(work/(version+"_check.npz"), allow_pickle=False) as check:
        contact, mismatch = [], []
        for eid, q, trace in zip(check["ids"], check["q"], check["trace"]):
            meta = json.loads((root/"evaluation_only"/(eid+".json")).read_text())
            xy = np.array(meta["pusher_position"])[q-15:q+10]
            mismatch.append(float(np.abs(trace-xy).max()))
            hit = np.asarray(meta["contact_points"])[q-4:q+11]
            contact.append((hit.reshape(3, 5) > 0).any(1))
    contact = np.stack(contact)
    print(version, "position deviation", max(mismatch), "contact counts", contact.sum(0))
    assert max(mismatch) <= .01
    assert not contact[:, 0].any() and contact[:, 1:].any(1).all()
    np.save(work/(version+"_contact.npy"), contact, allow_pickle=False)
    return {"max_pusher_discrepancy": max(mismatch), "contact_counts": contact.sum(0).tolist()}


def main():
    work = Path(os.environ["BM_SCRATCH"]) / "reproduction/independent_lewm_20261212"
    out = Path(os.environ["BM_REPO"]) / "runs/independent_lewm_20261212"
    model = load(work, out)
    report = dict(job=os.environ["SLURM_JOB_ID"], torch=torch.__version__, transformers=transformers.__version__,
                  architecture=sanity(model))
    print("Model checked", report)
    for version in ("v5b", "v5c"):
        root = Path(os.environ["BM_SCRATCH"])/"pusht"/VERSIONS[version]["corpus"]
        report[version] = prepare(root, work, version)
        report[version].update(verify(root, work, version))
    with np.load(work/"v5b_check.npz") as a, np.load(work/"v5c_check.npz") as b:
        assert np.array_equal(a["family"], b["family"])
    (out/"interface.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
