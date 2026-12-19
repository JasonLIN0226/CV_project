"""Policy-free two-process native setup check for RMBench Observe and Pick Up.

The released list is fixed before scanning. Continue in ascending order after
its last seed only when both native setups rejected a candidate as unstable.
No expert attempt, action rollout, demonstration or trial score is consulted.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))

from scripts.evaluate.native_rmbench_fifo import SOURCE, verify_source
from scripts.evaluate.native_rmbench_trace import (
    OBJECTS, POSE_ATOL, SCHEMA as TRACE_SCHEMA, ParityTrace, _pose_difference, _setup,
)

TASK = "observe_and_pickup"
SCHEMA = "rmbench-native-setup-v1"
CONFIG = "87fd435672bd2d03c2199b99008c5d030965dfe6e2e35fa2cbfe2313c202be08"
# Only the seed column of the auditable, pinned M1 release.
PUBLISHED = tuple(i for i in range(100000, 100102) if i not in (100090, 100093))
FIRST_RESERVE = 100102
N = 100


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def _new(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def _candidates():
    return itertools.chain(PUBLISHED, itertools.count(FIRST_RESERVE))


def _snapshot(env):
    robot = env.robot
    qpos = [*robot.get_left_arm_real_jointState(), *robot.get_right_arm_real_jointState()]
    return dict(setup=_setup(TASK, env), qpos=list(map(float, qpos)))


def _reset(env, args, unstable, index, seed):
    """Observe the unmodified pre-settle scene and the native stability decision."""
    gate = env.check_stable
    row = dict(seed=seed, episode_id=index)

    def measure():
        if "initial" in row:
            raise RuntimeError("Repeated stability gate")
        row["initial"] = _snapshot(env)
        result = gate()
        row["unstable_objects"] = list(result[1])
        return result

    env.check_stable = measure
    try:
        try:
            env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **args)
        except unstable as exc:
            origin = traceback.extract_tb(exc.__traceback__)[-1]
            if (type(exc) is not unstable or origin.name != "_init_task_env_" or origin.lineno != 143
                    or Path(origin.filename).resolve() != Path("envs/_base_task.py").resolve()
                    or not row.get("unstable_objects") or str(exc) != _reason(row)):
                raise
            row.update(stable=False, error=str(exc))
        else:
            if row.get("unstable_objects") != []:
                raise RuntimeError("Missing or inconsistent native stability gate")
            row.update(stable=True, settled=_snapshot(env))
    finally:
        env.check_stable = gate
    env.close_env(clear_cache=row["stable"] and (index+2) % args["clear_cache_freq"] == 0)
    return row


def _reason(row):
    return f"Objects is unstable in seed({row['seed']}), unstable objects: " + ", ".join(row["unstable_objects"])


def _fingerprint(left, right, files):
    a, b = left["setup"], right["setup"]
    c = a["choices"]
    names, ids = c["object_modelnames"], c["object_ids"]
    if (c != b["choices"] or not 1 <= len(names) == len(ids) <= 5
            or not 0 <= c["target_object_idx"] < len(names)
            or any(k not in files or type(i) is not int or f"model_data{i}.json" not in files[k]
                   for k, i in zip(names, ids))):
        raise ValueError("Object or target choice drift")
    poses = {"shelf", "target_object"} | {f"object[{i}]" for i in range(len(names))}
    if (a["poses"].keys() != poses or b["poses"].keys() != poses
            or any(_pose_difference(a["poses"][k], b["poses"][k]) > POSE_ATOL for k in poses)):
        raise ValueError("Object pose drift")
    x, y = left["qpos"], right["qpos"]
    if (len(x) != 14 or len(y) != 14 or not all(map(math.isfinite, x+y))
            or any(abs(i-j) > POSE_ATOL for i,j in zip(x,y))):
        raise ValueError("Robot qpos drift")


def _match(a, b, files, index, seed):
    for row in (a,b):
        if (row["seed"] != seed or row["episode_id"] != index
                or type(row["stable"]) is not bool or type(row["seed"]) is not int):
            raise ValueError(f"Candidate order changed at seed {seed}")
    if a["stable"] != b["stable"]:
        raise ValueError(f"Asymmetric native setup at seed {seed}")
    _fingerprint(a["initial"], b["initial"], files)
    if a["stable"]:
        if any(row["unstable_objects"] or "error" in row or
               row["initial"]["setup"]["choices"] != row["settled"]["setup"]["choices"] for row in (a,b)):
            raise ValueError(f"Inconsistent stable setup at seed {seed}")
        _fingerprint(a["settled"], b["settled"], files)
    elif (not a["unstable_objects"] or a["unstable_objects"] != b["unstable_objects"]
          or any("settled" in row or row["error"] != _reason(row) for row in (a,b))):
        raise ValueError(f"Unconfirmed native instability at seed {seed}")


def _combine(scans, released):
    if tuple(released) != PUBLISHED:
        raise ValueError("Original published seed order changed")
    a, b = scans
    files, runtime = a["model_files"], a["runtime"]
    if (a["trace_schema"] != TRACE_SCHEMA or b["trace_schema"] != TRACE_SCHEMA
            or files != b["model_files"] or files.keys() != set(OBJECTS)
            or any(not names or len(set(names)) != len(names) for names in files.values())
            or runtime != b["runtime"] or any(not runtime[k] for k in ("device", "cuda", "torch"))):
        raise ValueError("Unmatched runtime or asset enumeration")
    if len(a["rows"]) != len(b["rows"]):
        raise ValueError("Asymmetric scan lengths")
    seeds, excluded, episodes = [], [], []
    for seed, x, y in zip(_candidates(), a["rows"], b["rows"]):
        if len(seeds) == N:
            raise ValueError("Scan did not stop after 100 valid resets")
        _match(x, y, files, len(seeds), seed)
        if x["stable"]:
            seeds.append(seed)
            episodes.append(dict(seed=seed, setup=x["settled"]["setup"]))
        else:
            excluded.append(seed)
    if len(seeds) != N:
        raise ValueError("Incomplete stability evidence")
    return dict(schema=SCHEMA, task=TASK, source=SOURCE, method=_sha(HERE.read_bytes()),
                config_sha256=CONFIG, runtime=runtime, pose_atol=POSE_ATOL, scans=scans,
                published_seeds=list(PUBLISHED), seeds=seeds, excluded=excluded,
                reserve=[s for s in seeds if s >= FIRST_RESERVE],
                trace=dict(schema=a["trace_schema"], task=TASK, model_files=files, episodes=episodes))


def read_manifest(path, released):
    """Verify the checksum and rederive the entire schedule from both setup scans."""
    path = Path(path)
    data = path.read_bytes()
    if path.with_suffix(".sha256").read_text().strip() != f"{_sha(data)}  {path.name}":
        raise ValueError("Stability manifest checksum mismatch")
    body = json.loads(data)
    if _json(_combine(body["scans"], released)) != data:
        raise ValueError("Stability manifest differs from its evidence")
    return body


def _scan(env, args, unstable, runtime, reference=None):
    trace = ParityTrace(TASK).data
    batch = dict(runtime=runtime, model_files=trace["model_files"], trace_schema=trace["schema"], rows=[])
    if reference is not None and dict(reference, rows=[]) != batch:
        raise ValueError("Scan environment mismatch")
    env.suc = env.test_num = accepted = 0
    args["eval_mode"] = True
    with Path("rows.jsonl").open("xb") as output:
        for order, seed in enumerate(_candidates()):
            row = _reset(env, args, unstable, accepted, seed)
            output.write(_json(row))
            output.flush()
            batch["rows"].append(row)
            other = row if reference is None else reference["rows"][order]
            _match(other, row, batch["model_files"], accepted, seed)
            accepted += int(row["stable"])
            env.test_num = accepted
            print("setup", seed, "accepted", accepted, row.get("error", ""), flush=True)
            if accepted == N:
                return batch


class _Prepared(Exception):
    pass


def _native(entry):
    """Stop native main immediately after it constructs the original environment and arguments."""
    namespace = entry["main"].__globals__

    def get_model(policy, name):
        if (policy, name) != ("Mem-0", "get_model"):
            raise ValueError("Unexpected policy access")
        return lambda settings: None

    def stop(name, env, args, model, seed, test_num, video_size, instruction_type):
        if ((name, model, seed, test_num, instruction_type) != (TASK, None, 100000, N, "unseen")
                or args["task_config"] != "demo_clean" or args["render_freq"] != 0
                or args["clear_cache_freq"] != 5):
            raise ValueError("Unexpected native setup")
        raise _Prepared(env, args)

    namespace.update(eval_function_decorator=get_model, eval_policy=stop)
    try:
        entry["main"](entry["parse_args_and_config"]())
    except _Prepared as ready:
        return ready.args
    raise RuntimeError("Native main did not provide the requested task settings")


def _worker(cache, scan):
    verify_source(Path.cwd())
    sys.path.insert(0, str(Path("script").resolve()))
    entry = runpy.run_path("script/eval_policy.py", run_name="native_m1_setup")
    from test_render import Sapien_TEST
    import torch

    Sapien_TEST()
    runtime = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=str(torch.version.cuda))
    sys.argv = ["script/eval_policy.py", "--config", str(cache/"deploy_policy.yml"),
                "--overrides", "--task_name", repr(TASK), "--ckpt_setting", repr("m1mix")]
    env, args = _native(entry)
    reference = None if scan == 1 else json.loads(Path("../scan_1/scan.json").read_bytes())
    result = _scan(env, args, entry["UnStableError"], runtime, reference)
    _new(Path("scan.json"), _json(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=(TASK,), default=TASK)
    parser.add_argument("--scan", type=int, choices=(1,2), help=argparse.SUPPRESS)
    opts = parser.parse_args()
    root, cache, out = (p.resolve() for p in (opts.root, opts.cache, opts.out))
    if _sha((cache/"deploy_policy.yml").read_bytes()) != CONFIG:
        raise ValueError("Unrecognized pinned deployment configuration")
    if opts.scan:
        return _worker(cache, opts.scan)
    verify_source(root)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               LD_LIBRARY_PATH=os.pathsep.join(filter(None, (str(root.parent/"graphics/lib"),
                                                             os.environ.get("LD_LIBRARY_PATH")))),
               PYTHONPATH=os.pathsep.join(map(str, (PROJECT, PROJECT/"src", root/"policy/Mem-0", root))))
    scans = []
    for i in (1,2):
        folder = out/f"scan_{i}"
        folder.mkdir()
        for name in ("assets", "description", "envs", "script", "task_config", "policy"):
            (folder/name).symlink_to(root/name, target_is_directory=True)
        subprocess.run([sys.executable, "-u", str(HERE), "--root", str(root), "--cache", str(cache),
                        "--out", str(out), "--scan", str(i)], cwd=folder, env=env, check=True)
        scans.append(json.loads((folder/"scan.json").read_bytes()))
    report = _combine(scans, PUBLISHED)
    path = out/"manifest.json"
    data = _json(report)
    _new(path.with_suffix(".sha256"), f"{_sha(data)}  {path.name}\n".encode())
    _new(path, data)
    verified = read_manifest(path, PUBLISHED)
    print("verified", path, _sha(data), "excluded", verified["excluded"], "reserve", verified["reserve"])


if __name__ == "__main__":
    main()
