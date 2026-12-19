"""Check public RoboMemArena and PrediMem releases without fetching weights or datasets."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib.metadata
import json
import os
import shutil
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REPO = "OpenHelix-Team/RoboMemArena"
COMMIT = "830a31ae7c08fb99f514843275cd264a2bf36f16"
MODEL = "huashuolei/PrediMem"
REVISION = "e645741c2f34f27e1596bfa89e856d6f3560ed90"
VLA = "vla_alltask/"
VLM = "vlm_tasks1to26_ckpt74500/"
NORM = VLA + "assets/policy_assets/norm_stats.json"
NORM_SHA = "0c0d329a3345d2ea2e1348dac0edf4ae175085fac200cca1cab967aae1ae1767"
BENCH = "evaluation_benchmark/"
ASYNC = BENCH + "async_vlm26_reference/"
LAUNCHER = ASYNC + "run_fullvlm26_async_vlm_vla_csr_tsr.sh"
CONFIG = ASYNC + "fullvlm_v2_26_memory_tasks.json"
EVAL = ASYNC + "eval_fullvlm26_async_vlm_vla.py"
CHECKER = BENCH + "scripts/task2_26_reference_stage.py"
DRAWERS = [BENCH + "bddl/4_drawer_butter.bddl", BENCH + "bddl/5_butter_middle_drawer.bddl"]
FILES = [
    BENCH + "README.md", ASYNC + "README.md", CONFIG, EVAL, LAUNCHER, CHECKER, *DRAWERS,
    BENCH + "scripts/shared_pour_counter.py", BENCH + "scripts/policy_adapter.py",
    BENCH + "scripts/eval_tasks2_26.py", BENCH + "scripts/eval_common.py",
    BENCH + "openpi_minimal_runtime/keyframe_selection.py",
    BENCH + "openpi_minimal_runtime/eval_task1_qwen3_async_openpi_inference_vla_cam.py",
    "third_party/openpi_minimal/scripts/serve_policy.py",
]


def require(test, message):
    if not test:
        raise ValueError(message)


def fetch(url, limit):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "CV-project-robotics-preflight"})
            with urlopen(request, timeout=12) as response:
                data = response.read(limit + 1)
                require(response.status == 200 and len(data) <= limit, "invalid public response size")
                return data
        except (URLError, TimeoutError, http.client.HTTPException) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and 400 <= exc.code < 429:
                raise
            time.sleep(2**attempt)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, f"refusing to replace a different file at {path}")
        return
    with path.open("xb") as out:
        out.write(data)


def source_check(root):
    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1", 1500000))
    require(tree["sha"] == COMMIT and not tree["truncated"], "source revision mismatch or incomplete tree")
    entries = {e["path"]: e for e in tree["tree"] if e["type"] == "blob"}
    total = sum(entries[name]["size"] for name in FILES)
    require(total <= 1000000, "source subset exceeds preflight limit")
    files = {}
    for name in FILES:
        entry = entries[name]
        output = root / COMMIT / name if root else None
        if output and output.is_file():
            data = output.read_bytes()
        else:
            data = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}", entry["size"])
        blob = b"blob " + str(len(data)).encode() + b"\0" + data
        require(hashlib.sha1(blob).hexdigest() == entry["sha"], f"source blob mismatch for {name}")
        if output:
            save(output, data)
        files[name] = data.decode()
    tasks = {row["task_id"]: row["brief_description"] for row in json.loads(files[CONFIG])["tasks"]}
    require(set(tasks) == set(range(1, 27)), "unexpected task list")
    require(all(item in files[LAUNCHER] for item in (REVISION, NORM_SHA, VLA[:-1], VLM[:-1])),
            "launcher checkpoint routing changed")
    require("stage_eval._task_specs" in files[EVAL], "reference stage checker not found")
    return {
        "revision": COMMIT, "files": {name: entries[name]["sha"] for name in FILES},
        "subset_bytes": total, "task_count": len(tasks), "drawer_tasks": {i: tasks[i] for i in (4, 5)},
        "libero_assets_bytes": sum(e["size"] for p, e in entries.items()
                                   if p.startswith(BENCH + "libero_fork/libero/assets/")),
        "static_drawer_flags": {
            "cream_cheese_starts_on_top_in_both_bddl": all(
                "(In cream_cheese_1 wooden_cabinet_1_top_region)" in files[p] for p in DRAWERS
            ),
            "task4_checks_top": "08_Put_Butter_Top_Drawer" in files[CHECKER],
            "task5_checks_middle_or_bottom": 'StageSpec("08_Put_Butter_Middle_Drawer", _any_check(' in files[CHECKER],
        },
        "reconstructs_memory_from_history_before_k_max": (
            0 <= files[EVAL].find("build_visual_memory(self.J_hist") < files[EVAL].find("if self.k_max > 0")
        ),
    }


def weight_metadata(entry):
    # Do not follow the signed blob redirect. This is only a metadata probe.
    connection = http.client.HTTPSConnection("huggingface.co", timeout=15)
    try:
        connection.request("HEAD", f"/{MODEL}/resolve/{REVISION}/{entry['rfilename']}")
        response = connection.getresponse()
        require(response.status in (200, 302, 307), f"weight HEAD failed, HTTP {response.status}")
        require(response.getheader("X-Repo-Commit") == REVISION, "unexpected model revision")
        require(int(response.getheader("X-Linked-Size") or response.getheader("Content-Length")) == entry["size"],
                "weight size mismatch")
        digest = (response.getheader("X-Linked-ETag") or response.getheader("ETag") or "").strip('"')
        require(digest == entry["lfs"]["sha256"], "checkpoint index and public ETag disagree")
        return {"name": entry["rfilename"], "bytes": entry["size"], "sha256_from_index": digest}
    finally:
        connection.close()


def model_check():
    model = json.loads(fetch(f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true", 500000))
    require(model["sha"] == REVISION and not model["private"] and not model["gated"], "model is not public at pin")
    files = {row["rfilename"]: row for row in model["siblings"] if row["rfilename"].startswith((VLA, VLM))}
    require(len(files) == 63 and VLA + "params/_METADATA" in files, "incomplete drawer model manifest")
    prefix = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
    stats = fetch(prefix + NORM, 8192)
    require(hashlib.sha256(stats).hexdigest() == NORM_SHA, "normalization hash differs from official launcher")
    config = json.loads(fetch(prefix + VLM + "config.json", 8192))
    require("Qwen3VLForConditionalGeneration" in config["architectures"], "unexpected planner")
    largest_vla = max((v for p, v in files.items() if p.startswith(VLA)), key=lambda v: v["size"])
    return {
        "revision": REVISION, "normalization_sha256": NORM_SHA, "architecture": config["architectures"],
        "task_4_5_files": len(files), "task_4_5_bytes": sum(v["size"] for v in files.values()),
        "allow_patterns": [VLA + "*", VLM + "*"],
        "metadata_probes": [weight_metadata(entry) for entry in (largest_vla, files[VLM + "model.safetensors"])],
    }


def installed():
    versions = {}
    for package in ("mujoco", "robosuite", "torch", "transformers", "jax", "flax", "orbax-checkpoint", "tyro"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="Save verified source subset only")
    parser.add_argument("--report", type=Path, help="New JSON report path")
    args = parser.parse_args()
    info = {"scope": "Public metadata and partial source only. No simulator run or weight download.",
            "job": os.environ.get("SLURM_JOB_ID"), "python": sys.version.split()[0],
            "packages_in_probe_env": installed(), "errors": {}}
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=True)
        info["scratch_free_bytes"] = shutil.disk_usage(args.prepare).free
        info["source_subset"] = str(args.prepare / COMMIT)
    for name, check in (("benchmark", lambda: source_check(args.prepare)), ("planner_and_controller", model_check)):
        try:
            info[name] = check()
        except Exception as exc:
            info["errors"][name] = f"{type(exc).__name__}: {exc}"
    info["metadata_checked"] = not info["errors"]
    data = json.dumps(info, indent=2, sort_keys=True) + "\n"
    if args.report:
        save(args.report, data.encode())
    print(data, end="")
    return int(not info["metadata_checked"])


if __name__ == "__main__":
    raise SystemExit(main())
