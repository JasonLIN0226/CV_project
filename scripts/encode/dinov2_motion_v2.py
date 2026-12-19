"""Encode the checksum-verified Motion train and validation frames for FrameMorrow."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bounded_memory import runs
from bounded_memory.encoders import dinov2
from bounded_memory.environments.motion_v2 import frozen

REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    import torch
    device = torch.device(args.device)
    model = dinov2.load_model(REVISION, device)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("BM_REPO", str(ROOT))
    paths = frozen.Paths.from_config(runs.load_config(args.config)["assets"])
    folders = {"ordinary": paths.dataset, "long_gap": paths.longgap_receipt / "data/dataset"}
    datasets = {}
    index = {}
    for interval, root in folders.items():
        datasets[interval] = frozen.sha256(root / "manifest.json")
        records = json.loads((root / "manifest.json").read_text())["records"]
        # Siblings share many rendered frames. Encode identical pixels once within each pair.
        for pos in range(0, len(records), 2):
            pair = records[pos:pos + 2]
            if pair[0]["sibling"] != pair[1]["id"] or pair[1]["sibling"] != pair[0]["id"]:
                raise ValueError("incomplete scene pair")
            clips = []
            for rec in pair:
                path = root / rec["obs"]
                if frozen.sha256(path) != rec["obs_sha256"]:
                    raise ValueError(f"changed observations for {rec['id']}")
                with np.load(path, allow_pickle=False) as values:
                    clips.append(values["rgb"])
            pixels = np.concatenate(clips)
            _, first, inverse = np.unique([hashlib.sha256(f).hexdigest() for f in pixels],
                                          return_index=True, return_inverse=True)
            features = dinov2.encode_frames(model, pixels[first], device)[inverse]
            for rec, feat in zip(pair, np.split(features, [len(clips[0])]), strict=True):
                if feat.shape != (rec["frames"], 768) or not np.isfinite(feat).all():
                    raise ValueError(f"bad DINOv2 descriptors for {rec['id']}")
                path = args.out / (rec["id"] + ".npy")
                temp = path.with_suffix(f".{os.getpid()}.npy")
                np.save(temp, feat, allow_pickle=False)
                temp.replace(path)
                index[rec["id"]] = frozen.sha256(path)
            if pos % 200 == 0:
                print(f"{interval} {pos + 2}/{len(records)} episodes", flush=True)
    metadata = {"model": dinov2.REPO, "revision": REVISION, "datasets": datasets, "files": index}
    path = args.out / "metadata.json"
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(metadata, indent=2) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    main()
