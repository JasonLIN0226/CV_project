"""Stage the pinned public Mem-0 M1 demonstrations for offline diagnostics.

Only manifest.json publishes a completed, checked split. Keep --out and
HF_HOME on scratch. The released model's normalization is fixed across splits.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.aggregate_results.native_rmbench import audit


REPO = "qiuly/Mem-0-m1mix-dataset-RMBench"
REVISION = "8494d9af7506cf1072184fe672843fe29b7b03f4"
PIN = "571e85c58a899e3de1c4e5273613256ef6bdd98e6ab0fc03c6c938bc0da59696"
TASKS = ("observe_and_pickup", "put_back_block", "rearrange_blocks", "swap_blocks", "swap_T")
META = ("meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl")
CAMERA = "observation.image.head_camera"
DEPLOY = Path(__file__).resolve().parents[2] / "runs/original_benchmarks_20261214/m1_audit.json"
CHANNELS = [i for i in range(16) if i not in (6, 13)]


def sources(i):
    return (f"data/chunk-000/episode_{i:06d}.parquet",
            f"videos/chunk-000/{CAMERA}/episode_{i:06d}.mp4")


def save(path, /, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        if path.suffix == ".npz":
            np.savez(f, **arrays)
        else:
            f.write((json.dumps(arrays, indent=2, sort_keys=True) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def check_listing(files):
    names = [*META, *(name for i in range(250) for name in sources(i))]
    listing = {k: files[k] for k in names}
    if hashlib.sha256(json.dumps(listing, sort_keys=True).encode()).hexdigest() != PIN:
        raise ValueError("Mismatch with pinned M1 file names, sizes or hashes")
    return listing


def listing():
    from scripts.evaluate.native_rmbench_assets import HOME, HfApi, retry
    path = HOME / "native_rmbench" / f"{PIN}.json"
    if path.is_file():
        return check_listing(json.loads(path.read_text()))
    info = retry(HfApi().repo_info, repo_id=REPO, repo_type="dataset", revision=REVISION,
                 files_metadata=True, timeout=90)
    if info.sha != REVISION:
        raise ValueError(f"Unexpected revision {info.sha}")
    files = check_listing({f.rfilename: [f.size, f.lfs.sha256 if f.lfs else f.blob_id]
                           for f in info.siblings})
    save(path, **files)
    return files


def download(name, files):
    from scripts.evaluate.native_rmbench_assets import HUB, hf_hub_download, retry, verify
    path = Path(retry(hf_hub_download, repo_id=REPO, repo_type="dataset", revision=REVISION,
                      filename=name, cache_dir=HUB, etag_timeout=60))
    verify(path, *files[name])
    return path


def deployment(cache):
    _, report = audit(cache)
    if json.loads(DEPLOY.read_text()) != report:
        raise ValueError("Mismatched deployment cache")
    instructions = json.loads((cache / "task_instructions.json").read_text())["tasks"]
    stats = json.loads((cache / "norm_stats.json").read_text())
    return {k: v["global_task"] for k, v in instructions.items()}, stats


def queries(length):
    # The write at 30 follows the read at 30. Exclude the repeated terminal target.
    return list(range(60, length - 30, 30))


def index_rows(meta, instructions):
    info = json.loads(meta[META[0]].read_text())
    task_meta = [json.loads(line) for line in meta[META[1]].read_text().splitlines()]
    episodes = [json.loads(line) for line in meta[META[2]].read_text().splitlines()]
    if (info["fps"] != 30 or info["features"][CAMERA]["shape"] != [240, 320, 3]
            or task_meta != [dict(task_index=i, task=t) for i, t in enumerate(TASKS)]
            or len(episodes) != 250):
        raise ValueError("M1 observation or task schema changed")
    rows = []
    start = 0
    for i, ep in enumerate(episodes):
        task = TASKS[i // 50]
        if ep["episode_index"] != i or ep["tasks"] != [task]:
            raise ValueError(f"Episode/task ordering mismatch at {i}")
        n = ep["length"]
        rows.append(dict(episode_index=i, task=task, instruction=instructions[task],
                         length=n, start=start, split="dev" if i % 5 == 4 else "train",
                         path=f"episodes/{i:06d}.npz", queries=queries(n)))
        start += n
    if start != 92520 or sum(len(r["queries"]) for r in rows) != 2455:
        raise ValueError("Unexpected total frames or complete affected chunks")
    return rows


def normalize(values, stats, name):
    # Equivalent to Mem-0 scripts/tools_for_deploy/normlization.py:normalize_arms.
    out = np.array(values, dtype=np.float32, copy=True)
    low = np.asarray(stats[name + "_min"], dtype=np.float32)[:14]
    high = np.asarray(stats[name + "_max"], dtype=np.float32)[:14]
    active = high - low > 1e-8
    span = np.where(active, high - low, 1.0)
    out[:, :14] = 2.0 * (np.clip(out[:, :14], low, high) - low) / span - 1.0
    out[:, :14] *= active
    return out


def actions(table, row, stats):
    n, i = row["length"], row["episode_index"]
    frame = np.arange(n)
    for key, expected in (("frame_index", frame), ("index", frame + row["start"]),
                          ("task_index", TASKS.index(row["task"])), ("episode_index", i),
                          ("episode_id", i), ("subtask", row["instruction"]),
                          ("subtask_end", (frame >= n - 8).astype(int))):
        actual = np.asarray(table[key])
        if actual.shape != (n,) or not np.all(actual == expected):
            raise ValueError(f"Episode {i} invalid {key}")
    if not np.allclose(table["timestamp"], frame / 30, rtol=0, atol=2e-6):
        raise ValueError(f"Episode {i} invalid timestamps")
    state = np.asarray(table["observation.state"], np.float32)
    action = np.asarray(table["action"], np.float32)
    if (state.shape != (n, 16) or not np.isfinite(state).all() or np.any(state[:, [6, 13]])
            or action.shape != state.shape or not np.array_equal(action[:-1], state[1:])
            or not np.array_equal(action[-1], state[-1])):
        raise ValueError(f"Episode {i} invalid padding, shape or next-state action")
    return normalize(state, stats, "state"), normalize(action, stats, "action"), hashlib.sha256(state).hexdigest()


def resize(frame):
    if frame.shape != (240, 320, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected the native RGB head camera")
    return np.asarray(Image.fromarray(frame).resize((224, 224)))


def images(path, n):
    import av
    rgb = np.empty((n, 224, 224, 3), dtype=np.uint8)
    count = 0
    with av.open(str(path)) as video:
        stream, = video.streams.video
        stream.thread_count = 1
        for f in video.decode(stream):
            if count >= n or f.pts is None or f.pts * f.time_base * 30 != count:
                raise ValueError(f"Video timestamp or length mismatch at {count} in {path}")
            rgb[count] = resize(f.to_ndarray(format="rgb24"))
            count += 1
    if count != n:
        raise ValueError(f"Decoded {count} of {n} frames in {path}")
    return rgb


def decode(row, paths, out, stats):
    import pyarrow.parquet as pq
    table = pq.ParquetFile(paths[0]).read(use_threads=False).to_pydict()
    state, action, state_hash = actions(table, row, stats)
    rgb = images(paths[1], row["length"])
    dest = out / row["path"]
    fields = {k: row[k] for k in ("episode_index", "task", "instruction", "split")}
    save(dest, **fields, rgb=rgb, state=state, action=action,
         queries=np.asarray(row["queries"], dtype=np.int64))
    record = dict(row, raw_state_sha256=state_hash, rgb_sha256=hashlib.sha256(rgb).hexdigest(),
                  first_rgb_sha256=hashlib.sha256(rgb[0]).hexdigest(),
                  sha256=sha256(dest), source_pin=PIN)
    save(dest.with_suffix(".json"), **record)
    return record


def resume(row, out):
    dest = out / row["path"]
    receipt = dest.with_suffix(".json")
    if not receipt.is_file():
        return None
    record = json.loads(receipt.read_text())
    if (record["source_pin"] != PIN or any(record[k] != v for k, v in row.items())
            or sha256(dest) != record["sha256"]):
        raise ValueError(f"Stale or corrupted episode at {dest}")
    return record


def duplicates(rows):
    result = {}
    for field in ("first_rgb_sha256", "rgb_sha256", "raw_state_sha256"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        result[field] = [dict(ids=[r["episode_index"] for r in group],
                              crosses_split=len({r["split"] for r in group}) > 1)
                         for group in groups.values() if len(group) > 1]
    return result


def run(args):
    import av
    import PIL
    import pyarrow as pa
    from scripts.evaluate.native_rmbench_assets import HUB, disk_check, try_to_load_from_cache
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    instructions, stats = deployment(args.cache)
    files = listing()
    rows = index_rows({k: download(k, files) for k in META}, instructions)
    out = args.out.resolve()
    done = {r["episode_index"]: resume(r, out) for r in rows}
    pending = [r for r in rows if done[r["episode_index"]] is None]
    total = sum(r["length"] * (224 * 224 * 3 + 128) + 8192 for r in pending)
    remaining = sum(files[k][0] for r in pending for k in sources(r["episode_index"])
                    if not isinstance(try_to_load_from_cache(REPO, k, repo_type="dataset",
                                      revision=REVISION, cache_dir=HUB), str))
    disk_check([(out, total), (HUB, remaining)])
    print("pending", len(pending), "source bytes", remaining, "output bytes", total, flush=True)
    if args.plan:
        return
    with ThreadPoolExecutor(max_workers=2 * args.workers) as io:
        paths = {r["episode_index"]: [io.submit(download, k, files) for k in sources(r["episode_index"])]
                 for r in pending}

        def prepare(row):
            i = row["episode_index"]
            return decode(row, [f.result() for f in paths[i]], out, stats)

        with ThreadPoolExecutor(max_workers=args.workers) as cpu:
            for ix, record in enumerate(cpu.map(prepare, pending), 1):
                done[record["episode_index"]] = record
                if ix == 1 or ix % 10 == 0:
                    print("decoded", ix, "of", len(pending), flush=True)
    episodes = list(done.values())
    groups = duplicates(episodes)
    save(out / "duplicates.json", **groups)
    if any(g["crosses_split"] for matches in groups.values() for g in matches):
        raise ValueError("Cross-split duplicate found. Review duplicates.json before fitting.")
    counts = Counter(f"{e['task']}/{e['split']}" for e in episodes)
    save(out / "manifest.json", episodes=episodes, counts=dict(counts), duplicates=groups,
         source=REPO, revision=REVISION, source_pin=PIN, fps=30, action_channels=CHANNELS,
         family_scope="Episode split with exact input and trajectory checks. Physical reset IDs unavailable.",
         versions=dict(numpy=np.__version__, pillow=PIL.__version__, av=av.__version__, pyarrow=pa.__version__))
    print("complete", len(episodes), "episodes", dict(counts), "duplicate groups", groups, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("build/native_bench/released"))
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--plan", action="store_true", help="Verify metadata and estimate remaining disk")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
