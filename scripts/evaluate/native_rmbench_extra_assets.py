"""Complete the pinned RMBench object tree without replacing any staged files.

The pinned envs/utils/rand_create_cluttered_actor.py reads both JSON indexes
at import, including for demo_clean. The native asset installer already staged
the Aloha embodiment and rendered its two machine-specific CuRobo files.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluate.native_rmbench_assets import (
    ASSETS, HfApi, PINS, disk_check, fetch, retry, selected, verify,
)


REVISION = "5d8ff21038fba32ea549e9eee8497aaba9aab5cf"
EXTRA_PIN = "1cdffc6f671421e4802ba29541faad41f9ddabb0d6a5c6a40e7f15363ea26d3d"
INDEXES = {
    "objects/objaverse/list.json": [142, "9810a261369d969132497540fe56834342544da8"],
    "objects/same.json": [5964, "50bc598d632d229e9c822a92cfd60746a68afa42"],
}


def extra_files():
    info = retry(HfApi().repo_info, repo_id=ASSETS, repo_type="dataset", revision=REVISION,
                 files_metadata=True, timeout=90)
    files = {f.rfilename: [f.size, f.lfs.sha256 if f.lfs else f.blob_id]
             for f in info.siblings if f.rfilename.startswith("objects/")
             and not selected(ASSETS, f.rfilename)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if (info.sha != REVISION or digest != EXTRA_PIN
            or any(files.get(name) != ref for name, ref in INDEXES.items())):
        raise ValueError(f"Unexpected object manifest at {info.sha}, digest {digest}")
    return files


def stage(folder, files, workers):
    jobs = []
    for name, (size, digest) in files.items():
        target = folder / name
        if target.is_symlink() or not target.resolve().is_relative_to(folder):
            raise ValueError(f"Unexpected symlink in {target}")
        if target.exists():
            verify(target, size, digest)
        else:
            jobs.append((ASSETS, name, size, digest, folder))
    disk_check([(folder, sum(job[2] for job in jobs))])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(fetch, jobs), 1):
            if i % 25 == 0:
                print("downloaded and verified", i, "of", len(jobs), flush=True)
    print("verified", len(files), "files, newly staged", len(jobs), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--imports-only", action="store_true", help="Only the two import-time indexes")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    folder = args.root.resolve() / "assets"
    if PINS[ASSETS][1] != REVISION or not (folder / "_download.py").is_file():
        raise ValueError("Use the pinned RMBench root and asset release")
    stage(folder, INDEXES, args.workers)
    items = json.loads((folder / "objects/objaverse/list.json").read_text())
    same = json.loads((folder / "objects/same.json").read_text())
    if not isinstance(same, dict) or not {"item_names", "list_of_items"}.issubset(items):
        raise ValueError("Invalid upstream object indexes")
    print("RMBench import indexes ready", REVISION, flush=True)
    if not args.imports_only:
        remaining = {k: v for k, v in extra_files().items() if k not in INDEXES}
        stage(folder, remaining, args.workers)


if __name__ == "__main__":
    main()
