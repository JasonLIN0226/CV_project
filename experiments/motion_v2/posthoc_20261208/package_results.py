#!/usr/bin/env python3
"""事后探索性分析，未预登记 -- assemble results/motion_v2/posthoc_20261208/ from the Burst run folders.

Copies (never moves or edits) the named source folders and files into a new package folder, re-verifies every
SHA256SUMS* file found inside the copies against the copied bytes, and writes status.json (note first) and a
top-level SHA256SUMS over every packaged file.  Paths inside the package are relative; the source root is
recorded once in status.json.

  python package_results.py --root /scratch/xy3257/motion-v2-20261208-posthoc \
      --item snapshots_gpu=snapshots --item online_batch1=online/batch1 \
      --item online_batch1_summary=online/batch1_summary --item logs/posthoc-exp1-69886.stdout.log=logs/ ... \
      --accounting accounting.json --out package/results/motion_v2/posthoc_20261208
"""
import argparse
import datetime
import fnmatch
import hashlib
import json
import shutil
import sys
from pathlib import Path

NOTE = "事后探索性分析，未预登记"
DEFAULT_EXCLUDE = ("__pycache__", "*.pyc")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def excluded(rel, patterns):
    return any(fnmatch.fnmatch(part, pattern) for part in Path(rel).parts for pattern in patterns)


def copy_item(src, dest, patterns, problems):
    """Copy a file or a folder tree; returns (files, bytes).  Symlinks are not followed and are reported."""
    files = size = 0
    if src.is_symlink():
        problems.append(f"symlink not copied: {src}")
        return 0, 0
    if src.is_file():
        target = dest / src.name if dest.is_dir() or str(dest).endswith("/") else dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise SystemExit(f"{target} already exists in the package")
        shutil.copy2(src, target)
        return 1, target.stat().st_size
    if not src.is_dir():
        problems.append(f"missing source: {src}")
        return 0, 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if excluded(rel, patterns):
            continue
        if path.is_symlink():
            problems.append(f"symlink not copied: {path}")
            continue
        if path.is_file():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise SystemExit(f"{target} already exists in the package")
            shutil.copy2(path, target)
            files += 1
            size += target.stat().st_size
    return files, size


def verify_inner_sums(out):
    """Every SHA256SUMS* file inside the package, checked against the copied files next to it."""
    results = {}
    for sums in sorted(out.rglob("SHA256SUMS*")):
        if sums.parent == out and sums.name == "SHA256SUMS":
            continue  # the package's own list, written last
        if sums.suffix == ".sha256":
            continue
        entries, mismatched, missing = 0, [], []
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            digest, _, name = line.partition("  ")
            name = name[2:] if name.startswith("./") else name
            entries += 1
            target = sums.parent / name
            if not target.is_file():
                missing.append(name)
            elif sha256_file(target) != digest.strip():
                mismatched.append(name)
        results[str(sums.relative_to(out))] = {"entries": entries, "mismatched": mismatched,
                                               "missing_in_package": missing}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Burst run root; relative item sources live here")
    parser.add_argument("--item", action="append", default=[], metavar="SRC=DEST",
                        help="source (relative to --root) and destination inside the package; a DEST ending in / "
                             "is a folder that receives the file")
    parser.add_argument("--exclude", action="append", default=list(DEFAULT_EXCLUDE), help="glob on path parts")
    parser.add_argument("--accounting", type=Path, default=None, help="accounting.json from account_gpu.py")
    parser.add_argument("--extra-status", type=Path, default=None,
                        help="optional JSON object merged into status.json under 'run_facts'")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    args.out.mkdir(parents=True)
    problems, items = [], []
    for spec in args.item:
        src_text, sep, dest_text = spec.partition("=")
        if not sep or not src_text or not dest_text:
            raise SystemExit(f"--item needs SRC=DEST, got {spec!r}")
        src = Path(src_text) if Path(src_text).is_absolute() else args.root / src_text
        dest = args.out / dest_text
        if dest_text.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
        files, size = copy_item(src, dest, args.exclude, problems)
        items.append({"source": str(src), "destination": dest_text, "files": files, "bytes": size})
        if files == 0:
            problems.append(f"nothing copied from {src}")
    if args.accounting is not None:
        files, size = copy_item(args.accounting, args.out / "accounting.json", args.exclude, problems)
        items.append({"source": str(args.accounting), "destination": "accounting.json", "files": files, "bytes": size})
    inner = verify_inner_sums(args.out)
    for name, check in inner.items():
        if check["mismatched"]:
            problems.append(f"{name}: {len(check['mismatched'])} copied file(s) do not match, e.g. {check['mismatched'][0]}")
    accounting = None
    if args.accounting is not None and args.accounting.is_file():
        data = json.loads(args.accounting.read_text())
        accounting = {k: data.get(k) for k in ("rule", "a100_seconds_listed_jobs",
                                               "a100_seconds_all_gpu_rows_since_start",
                                               "budget_a100_seconds_experiments_1_and_2",
                                               "remaining_against_budget_all_gpu_rows", "within_budget",
                                               "still_running_or_pending")}
    status = {"note": NOTE,
              "status": "completed" if not problems else "completed_with_problems",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "source_root": str(args.root), "items": items, "excluded_globs": args.exclude,
              "inner_checksums_reverified": inner, "problems": problems, "gpu_accounting": accounting,
              "run_facts": json.loads(args.extra_status.read_text()) if args.extra_status else None,
              "test_or_confirmation_data_opened": False,
              "existing_files_modified": False}
    with (args.out / "status.json").open("x", encoding="utf-8") as handle:
        json.dump(status, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    listing = sorted(p for p in args.out.rglob("*") if p.is_file() and p != args.out / "SHA256SUMS")
    with (args.out / "SHA256SUMS").open("x", encoding="utf-8") as handle:
        for path in listing:
            handle.write(f"{sha256_file(path)}  {path.relative_to(args.out).as_posix()}\n")
    print(json.dumps({"status": status["status"], "files": len(listing) + 1,
                      "bytes": sum(p.stat().st_size for p in listing), "problems": problems,
                      "inner_checksum_files": len(inner)}, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
