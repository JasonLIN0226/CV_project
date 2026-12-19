"""Stage the pinned Mem-0 M1 release, Qwen 2B and demo_clean simulator assets.

Run from the project root with HF_HOME on scratch. The released text cache is
read-only. Downloaded shards stay in the Hub cache for interrupted jobs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import HfApi, constants, hf_hub_download, try_to_load_from_cache

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from scripts.aggregate_results.native_rmbench import CHECKPOINT, REVISION, audit


MEM = "qiuly/Mem-0-m1mix-RMBench"
QWEN = "Qwen/Qwen3-VL-2B-Instruct"
ASSETS = "TianxingChen/RMBench"
HOME = Path(os.environ.get("HF_HOME", constants.HF_HOME)).expanduser().resolve()
HUB = HOME / "hub"
EXPECTED = "df149a0d27c85ad76217552c4005bee0094f6068fdb92bd9f6b256190f5aa09a"
# Each pin covers the sorted mapping of selected names to (byte size, LFS SHA256
# or Git blob ID) in the public repository's files_metadata response.
PINS = {
    MEM: ("model", "cbad460ff0f6b19bd2dd20110bc1460a7b4c9931",
          "8ce91437f66e894b9fd0534dfed3886023de004806733ee8c0ef4e1b25fcd750"),
    QWEN: ("model", "89644892e4d85e24eaac8bacfd4f463576704203",
           "b924f83fa44f2b5080f36c32c7e168837670b9ab0ed3c8ca4d4d4e4cd41e98f5"),
    ASSETS: ("dataset", "5d8ff21038fba32ea549e9eee8497aaba9aab5cf",
             "31d72123fe8bda1df3cd7f97517b088b46f7071f1da497385425f44622e868fb"),
}
OBJECTS = {"002_breadbasket", "005_button", "007_T_block", "008_shelf",
           "009_toycar", "010_mouse", "011_stapler", "012_bell", "013_playingcards"}
ARM = "embodiments/aloha-agilex/"
OUTPUTS = [ARM + "curobo_" + side + ".yml" for side in ("left", "right")]
CHUNK = 8 * 1024**2


def selected(repo, name):
    if repo == MEM:
        return name in {f"checkpoint/{CHECKPOINT}.part{i:02d}" for i in range(9)}
    if repo == QWEN:
        return name in {"model.safetensors", "chat_template.json", "config.json",
                        "generation_config.json", "preprocessor_config.json", "merges.txt",
                        "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json",
                        "vocab.json"}
    return (name.startswith(ARM) and name not in OUTPUTS) or (
        name.startswith("objects/") and name.split("/")[1] in OBJECTS)


def retry(func, **kwargs):
    for attempt in range(5):
        try:
            return func(**kwargs)
        except Exception as e:
            if attempt == 4 or getattr(e, "errno", None) in (13, 28, 122):
                raise
            print("retry", attempt + 1, kwargs.get("filename", kwargs["repo_id"]),
                  type(e).__name__, flush=True)
            time.sleep(2 ** (attempt + 1))


def manifest(repo):
    kind, revision, pin = PINS[repo]
    cached = HOME / "native_rmbench" / f"{pin}.json"
    if cached.is_file():
        files = json.loads(cached.read_text())
    else:
        info = retry(HfApi().repo_info, repo_id=repo, repo_type=kind, revision=revision,
                     files_metadata=True, timeout=90)
        if info.sha != revision:
            raise ValueError(f"Wrong Hub revision for {repo}: {info.sha}")
        files = {f.rfilename: [f.size, f.lfs.sha256 if f.lfs else f.blob_id]
                 for f in info.siblings if selected(repo, f.rfilename)}
    encoded = json.dumps(files, sort_keys=True).encode()
    if hashlib.sha256(encoded).hexdigest() != pin:
        raise ValueError(f"Unexpected file names, sizes or hashes for {repo} at {revision}")
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as tmp:
            tmp.write(encoded)
        os.replace(tmp.name, cached)
    print(repo, revision, len(files), "files", sum(v[0] for v in files.values()), "bytes", flush=True)
    return files


def verify(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Expected {size} bytes at {path}")
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Hash mismatch at {path}, expected {digest}, got {h.hexdigest()}")


def disk_check(allocations):
    devices = {}
    for path, size in allocations:
        if not size:
            continue
        while not path.exists():
            path = path.parent
        disk = devices.setdefault(path.stat().st_dev, [path, 0])
        disk[1] += size
    for path, required in devices.values():
        available = shutil.disk_usage(path).free
        print("disk", path, "free", available, "additional bytes", required, flush=True)
        if available < required + 512 * 1024**2:
            raise OSError(f"Insufficient scratch space on {path}")


def fetch(job):
    repo, name, size, digest, folder = job
    kind, revision, _ = PINS[repo]
    path = folder / name if folder else None
    if path and not path.resolve().is_relative_to(folder):
        raise ValueError(f"Unexpected symlink destination for {path}")
    if not path or not path.exists():
        path = Path(retry(hf_hub_download, repo_id=repo, repo_type=kind, filename=name,
                          revision=revision, local_dir=folder, cache_dir=HUB, etag_timeout=60))
    verify(path, size, digest)
    if size > 100_000_000:
        print("verified", name, size, flush=True)
    return path


def assemble(checkpoint, parts, total):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    partial = checkpoint.with_name(checkpoint.name + ".assembling")
    if partial.is_symlink():
        raise ValueError(f"Refusing to write through {partial}")
    with partial.open("wb") as out:
        for name in sorted(parts):
            with parts[name].open("rb") as stream:
                for chunk in iter(lambda: stream.read(CHUNK), b""):
                    digest.update(chunk)
                    out.write(chunk)
        out.flush()
        os.fsync(out.fileno())
        if out.tell() != total or digest.hexdigest() != EXPECTED:
            raise ValueError(f"Assembly check failed, SHA256 {digest.hexdigest()}")
    os.replace(partial, checkpoint)


def configure(root):
    # Same substitutions as script/update_embodiment_config_path.py, restricted
    # to the two verified templates needed by the Aloha embodiment.
    for name in OUTPUTS:
        target = root / "assets" / name
        template = target.with_name(target.stem + "_tmp.yml").read_text()
        rendered = template.replace("${ASSETS_PATH}", str(root)).replace("$ASSETS_PATH", str(root))
        if "$ASSETS_PATH" in rendered or "${ASSETS_PATH}" in rendered or str(root) not in rendered:
            raise ValueError(f"Could not resolve paths for {target}")
        if target.is_symlink():
            raise ValueError(f"Unexpected symlink at {target}")
        if not target.exists() or target.read_text() != rendered:
            with tempfile.NamedTemporaryFile("w", dir=target.parent, delete=False) as tmp:
                tmp.write(rendered)
            os.replace(tmp.name, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("build/native_bench/released"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan", action="store_true", help="Check metadata and disk only")
    args = parser.parse_args()
    root = args.root.resolve()
    checkpoint = args.checkpoint.absolute()
    if checkpoint.name != CHECKPOINT or checkpoint.is_symlink() or args.workers < 1:
        parser.error(f"Expected a regular {CHECKPOINT} path and positive --workers")
    verify(root / "assets/_download.py", 227,
           "9838c8f502591f9084f6e2e56f42e02f8f293923647ba2a9dfb86d148d06c6dd")
    verify(root / "policy/Mem-0/checkpoints/_download.py", 350,
           "8b3ec0dccb9cf62dfe03ef8ec234cd35f737128bda59917095cdd39e10efc3ae")
    _, receipt = audit(args.cache)
    pinned = PROJECT / "runs/original_benchmarks_20261214/m1_audit.json"
    if (receipt != json.loads(pinned.read_text()) or REVISION != PINS[MEM][1]
            or receipt["released_checkpoint_sha256"] != EXPECTED):
        raise ValueError("Wrong Mem-0 release, normalization or evaluation settings")
    paths = {MEM: None, QWEN: root / "policy/Mem-0/checkpoints/Qwen3-VL-2B-Instruct",
             ASSETS: root / "assets"}
    files = {repo: manifest(repo) for repo in paths}
    total = sum(v[0] for v in files[MEM].values())
    assembled = checkpoint.exists()
    if assembled:
        verify(checkpoint, total, EXPECTED)
    allocations = [] if assembled else [(checkpoint.parent, total)]
    jobs = []
    for repo, folder in paths.items():
        if repo == MEM and assembled:
            continue
        for name, (size, digest) in files[repo].items():
            jobs.append((repo, name, size, digest, folder))
            if folder:
                if not (folder / name).exists():
                    allocations.append((folder, size))
            elif not isinstance(try_to_load_from_cache(repo, name, revision=REVISION,
                                                       cache_dir=HUB), str):
                allocations.append((HUB, size))
    disk_check(allocations)
    if args.plan:
        return
    jobs.sort(key=lambda job: -job[2])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(fetch, jobs))
    if not assembled:
        parts = {job[1]: p for job, p in zip(jobs, results) if job[0] == MEM}
        assemble(checkpoint, parts, total)
    configure(root)
    print(json.dumps(dict(verified=True, checkpoint=str(checkpoint), sha256=EXPECTED,
                          assets=str(paths[ASSETS]), qwen=str(paths[QWEN]), cache=str(args.cache),
                          hf_home=str(HOME), revisions={r: pin[1] for r, pin in PINS.items()})))


if __name__ == "__main__":
    main()
