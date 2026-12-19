"""Cache only native-stride inputs for the development acquisition comparison."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from bounded_memory.environments.pusht.corpora import VERSIONS
from scripts.evaluate.independent_lewm_model import load
from scripts.prepare_data.independent_lewm_development import command_stream


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0]))
        if "evaluation_only" in path.parts or "predictors" in path.parts:
            raise PermissionError("No privileged or legacy assets")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def split(records, stage):
    groups = {}
    for r in records:
        if r["split"] != stage:
            continue
        groups.setdefault(r["family_id"], []).append(r)
    assert len(groups) == (960 if stage == "train" else 32)
    assert all(len(v) == 3 for v in groups.values())
    if stage == "train":
        order = sorted(groups, key=lambda k: digest(("native-v1/"+str(k)).encode()))
        flat = lambda keys: sorted([r for k in keys for r in groups[k]], key=lambda r: digest(r["id"].encode()))
        return {"reader": flat(order[:720]), "selector": flat(order[720:])}
    return {"validation": sorted([r for g in groups.values() for r in g], key=lambda r: (r["environment_seed"], r["id"]))}


def observation(root, record):
    p = root/"observations"/(record["id"]+".npz")
    assert p == root/record["observations"]
    q = record["query_frame"]
    with np.load(p, allow_pickle=False) as data:
        z = data["rgb"][q%5:q+6:5].copy()
        actions = data["actions_absolute"][:q+5]
    relative, _ = command_stream(actions)
    selected = relative[q-15:q+5].reshape(4, 10)
    assert np.abs(selected).max() <= 1 and (q//5)+2 == len(z) and q//5 >= 6
    return torch.from_numpy(z), torch.from_numpy(selected)


@torch.inference_mode()
def pack(model, mu, sd, root, records):
    frames, actions = [], []
    for start in range(0, len(records), 24):
        items = [observation(root, row) for row in records[start:start+24]]
        values = torch.cat([model.encode(a) for a in torch.cat([v[0] for v in items]).split(32)])
        frames.extend(values.split([len(v[0]) for v in items]))
        actions.extend(v[1] for v in items)
        if start % 240 == 0:
            print("native encodings", start+len(items), "of", len(records))
    q = torch.tensor([len(v)-2 for v in frames])
    x = pad_sequence([v[:-1] for v in frames], batch_first=True)
    action = (torch.stack(actions)-mu.repeat(5))/sd.repeat(5)
    def window(t):
        return torch.stack([t[:, :3], t[:, 1:]], dim=1)
    recent = window(torch.stack([v[-5:-1] for v in frames]))
    act = window(action)
    p = torch.cat([model(z, a)[:, -1] for z, a in zip(recent.flatten(0, 1).split(128),
                                                       act.flatten(0, 1).split(128))]).reshape(len(records), 2, 192)
    targets = torch.stack([v[-2:] for v in frames])
    assert all(t.isfinite().all() for t in [x, act, p, targets])
    return dict(x=x, q=q, act=act, pred=p, target=targets)


def main():
    sys.addaudithook(guard)
    stage = sys.argv[1]
    assert stage in ("train", "validation")
    start = time.perf_counter()
    root = Path(os.environ["BM_SCRATCH"])/"pusht"/VERSIONS["v5b"]["corpus"]
    home = Path(os.environ["BM_SCRATCH"])/"reproduction/independent_lewm_20261212"
    out = Path(os.environ["BM_REPO"])/"runs/independent_lewm_20261212"
    folder = home/"native_v1"
    folder.mkdir(exist_ok=True)
    interface = json.loads((out/"interface.json").read_text())
    norm = json.loads((out/"normalization.json").read_text())
    assert norm["action_sha256"] == "db62c4b5317b53e1e256140146b512419a79f27f805f411637a18be8bcc18011"
    assert json.loads((out/"development.json").read_text())["v5b"]["passes"]
    model = load(home, out)
    index = root/"observation_index.json"
    assert digest(index.read_bytes()) == interface["v5b"]["manifest_sha256"]
    subsets = split(json.loads(index.read_text())["records"], stage)
    report = {"job": os.environ["SLURM_JOB_ID"], "source_sha256": digest(Path(__file__).read_bytes()),
              "protocol_sha256": digest((out/"acquisition_plan.md").read_bytes()), "stage": stage, "device": "cpu"}
    for name, rows in subsets.items():
        if (folder/(name+".pt")).exists():
            raise FileExistsError("Use a separate native work directory to regenerate")
        tensors = pack(model, torch.tensor(norm["mean"]), torch.tensor(norm["std"]), root, rows)
        q = tensors["q"]
        if name == "reader":
            valid = torch.arange(tensors["x"].shape[1])[None] <= q[:, None]
            observed = tensors["x"][valid]
            torch.save(dict(mean=observed.mean(0), std=observed.std(0, unbiased=False).clamp_min(1e-5)),
                       folder/"observation_scale.pt")
        if name == "validation":
            assert torch.equal(tensors["act"].reshape(32, 3, 2, 3, 10),
                               tensors["act"][::3, None].expand(-1, 3, -1, -1, -1))
            raw = (tensors["pred"]-tensors["target"]).square().mean(-1).numpy()
            with np.load(out/"v5b_outcomes.npz") as old:
                np.testing.assert_allclose(raw, old["observed"][:, :2], atol=1e-5, rtol=0)
            report["matched_A0"] = raw.mean(0).tolist()
        save = folder/(name+".pt")
        torch.save(tensors, save.with_suffix(".tmp"))
        save.with_suffix(".tmp").replace(save)
        report[name] = {"episodes": len(rows), "families": len(rows)//3,
                        "frames_encoded": int((q+2).sum()), "forecast_examples": len(rows)*2,
                        "terminal_native_range": [int(q.min()), int(q.max())], "fields": list(tensors),
                        "episode_order_sha256": digest(" ".join(r["id"] for r in rows).encode()),
                        "pack_sha256": digest(save.read_bytes())}
    report["seconds"] = time.perf_counter()-start
    (out/("native_"+stage+".json")).write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
