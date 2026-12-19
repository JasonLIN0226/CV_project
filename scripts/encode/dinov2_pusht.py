"""Encode the released PushT train and validation frames for the DINOv2 FrameMorrow selector."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bounded_memory.encoders import dinov2
from bounded_memory.environments.pusht.corpora import VERSIONS

REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


def fingerprint(out, records):
    """Hash sorted 'episode-id SHA256-of-npy' lines, including a trailing newline per line."""
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda r: r["id"]):
        path = out / f"{record['id']}.npy"
        if np.load(path, mmap_mode="r", allow_pickle=False).shape[1:] != (768,):
            raise ValueError(f"invalid feature dimensions at {path}")
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{record['id']} {file_hash}\n".encode())
    return {"episodes": len(records), "descriptor_sha256": digest.hexdigest(),
            "metadata_sha256": hashlib.sha256((out / "metadata.json").read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--version", required=True, choices=["v5b", "v5c"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--verify-only", type=Path, metavar="JSON",
                    help="Audit descriptor files and write their aggregate SHA-256 without running the encoder")
    args = ap.parse_args()
    corpus = VERSIONS[args.version]["corpus"]
    data = args.data_root / corpus
    out = args.data_root / f"{corpus}-dinov2"
    out.mkdir(exist_ok=True)
    index = data / "observation_index.json"
    config = {"corpus": corpus, "input_index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
              "model": dinov2.REPO, "revision": REVISION, "splits": ["train", "validation"],
              "feature": "final CLS, 224x224 bicubic resize and ImageNet normalization"}
    manifest = out / "metadata.json"
    if args.verify_only and not manifest.is_file():
        raise FileNotFoundError(manifest)
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError(f"incompatible features in {out}")
    groups = defaultdict(list)
    for record in json.loads(index.read_text())["records"]:
        if record["split"] in config["splits"]:
            groups[record["family_id"]].append(record)
    if args.verify_only:
        records = [r for family in groups.values() for r in family]
        result = {"corpus": corpus, "revision": REVISION, **fingerprint(out, records)}
        args.verify_only.write_text(json.dumps(result, indent=2) + "\n")
        return
    manifest.write_text(json.dumps(config, indent=2) + "\n")
    model = dinov2.load_model(REVISION, args.device)
    for i, siblings in enumerate(groups.values(), 1):
        remaining = [r for r in siblings if not (out / f"{r['id']}.npy").exists()]
        if not remaining:
            continue
        unique, images, indices = {}, [], {}
        for r in remaining:
            with np.load(data / r["observations"], allow_pickle=False) as obs:
                rgb = obs["rgb"]
            seq = []
            for frame in rgb:
                key = frame.tobytes()
                if key not in unique:
                    unique[key] = len(images)
                    images.append(frame)
                seq.append(unique[key])
            indices[r["id"]] = seq
        features = dinov2.encode_frames(model, images, args.device, args.batch)
        if features.shape != (len(images), 768) or not np.isfinite(features).all():
            raise ValueError("invalid DINOv2 descriptors")
        for eid, seq in indices.items():
            dest = out / f"{eid}.npy"
            tmp = dest.with_suffix(f".{os.getpid()}.partial.npy")
            np.save(tmp, features[seq], allow_pickle=False)
            tmp.replace(dest)
        if i % 50 == 0 or i == len(groups):
            print(f"encoded {i}/{len(groups)} families", flush=True)


if __name__ == "__main__":
    main()
