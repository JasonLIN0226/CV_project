"""Verify the shared Motion v2 tar and expand the original readers and both datasets into private scratch."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bounded_memory import runs
from bounded_memory.environments.motion_v2 import frozen

REPO = Path(os.environ.get("BM_REPO", ROOT)).resolve()
ARCHIVE = "motion-v2-frozen-assets-v1.tar"
DIGEST = "e73a6cd8f166dba382e5677541b308a9970a184369a3990a1ba150b350513602"
CONFIG = ROOT / "configs/motion_v2/frozen.yaml"
ORDINARY = REPO / "results/motion_v2/v2_2/step1/data/dataset/manifest.json"
LONG_GAP = REPO / "results/motion_v2/step3_4/cpu"


def expand_dataset(path, target, manifest_path):
    records = json.loads(manifest_path.read_text())["records"]
    expected = {r[k]: r[k + "_sha256"] for r in records for k in ("obs", "eval")}
    seen = set()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or len(parts) < 3:
                continue
            name = "/".join(parts[-3:])
            if name not in expected:
                continue
            if name in seen:
                raise ValueError(f"duplicate {name} in {path}")
            data = archive.read(member)
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise ValueError(f"episode checksum mismatch for {name}")
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            seen.add(name)
    if seen != expected.keys():
        raise ValueError(f"{path} is missing {len(expected.keys() - seen)} registered files")
    shutil.copyfile(manifest_path, target / "manifest.json")
    return len(seen)


def unpack(source, stage):
    tar = source / ARCHIVE
    declared = (source / "SHA256SUMS").read_text().split()
    if declared != [DIGEST, ARCHIVE] or frozen.sha256(tar) != DIGEST:
        raise ValueError("frozen tar differs from its release checksum")
    expected = dict(line.split(maxsplit=1)[::-1] for line in (source / "MEMBERS.sha256").read_text().splitlines())
    seen = set()
    with tarfile.open(tar, "r:") as archive:
        for member in archive:
            if member.isdir():
                continue
            name = str(PurePosixPath(member.name))
            relative = PurePosixPath(name)
            if (not member.isfile() or name not in expected or name in seen or relative.is_absolute()
                    or ".." in relative.parts):
                raise ValueError(f"unexpected tar member {name}")
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if frozen.sha256(dest) != expected[name]:
                raise ValueError(f"tar member checksum mismatch for {name}")
            seen.add(name)
    if seen != expected.keys() or len(seen) != 1479:
        raise ValueError(f"tar member inventory mismatch ({len(seen)} files)")
    return len(seen)


def paths_at(root):
    os.environ["BM_MOTION_ROOT"] = str(root.absolute())
    os.environ["BM_REPO"] = str(REPO)
    return frozen.Paths.from_config(runs.load_config(CONFIG)["assets"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "assets"
        stage.mkdir()
        members = unpack(args.source, stage)
        paths = paths_at(stage)
        ordinary_zip, = stage.rglob("data.zip")
        long_zip, = stage.rglob("motion-v2-step34-cpu-20261101.zip")
        ordinary_files = expand_dataset(ordinary_zip, paths.dataset, ORDINARY)
        # The compressed handoff contains the large NPZ files. Git supplies the original receipt and index.
        shutil.copytree(LONG_GAP, paths.longgap_receipt, dirs_exist_ok=True)
        long_files = expand_dataset(long_zip, paths.longgap_receipt / "data/dataset",
                                    LONG_GAP / "data/dataset/manifest.json")
        for name in ("encoder_metadata.json", "index.json"):
            shutil.copyfile(paths.evidence / "longgap_features" / name, paths.longgap_features / name)
        checks = frozen.verify(paths, frozen.INTERVALS)
        if args.out.exists():
            frozen.verify(paths_at(args.out), frozen.INTERVALS)
        else:
            stage.rename(args.out)
    receipt = {"archive": str(args.source / ARCHIVE), "sha256": DIGEST, "bytes": (args.source / ARCHIVE).stat().st_size,
               "tar_members_verified": members, "ordinary_episode_files_verified": ordinary_files,
               "long_gap_episode_files_verified": long_files, "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "verified": {k: part.get("checked", part["ok"]) for k, part in checks.items()}}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
