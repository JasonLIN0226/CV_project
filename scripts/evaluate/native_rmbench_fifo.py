"""Run either M1 policy through the same public Mem-0 evaluation loop."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.aggregate_results.native_rmbench import CHECKPOINT, TASKS, audit, read_log


SOURCE = "fbd96fc57adef6d2915034fdefbc3f85899873c2"
RECEIPT = Path(__file__).resolve().parents[2] / "runs/original_benchmarks_20261214/m1_audit.json"
BLOBS = {
    "script/eval_policy.py": "a6227ca17a9a033b5bae3490614e85c2d49dadfd",
    "task_config/demo_clean.yml": "0ceff64b1d1d18848ddebb3e4d1267b57c4cdf04",
    "task_config/_eval_step_limit.yml": "1e757a634325b31a397d9a8df1dedab1fd279a4c",
    "envs/_base_task.py": "e0ea0d86b23fd8b14e8a14566677e2629b4e5e33",
    "envs/observe_and_pickup.py": "55b51f662c7388a782a21bc5f7cd8dccd8051ffc",
    "envs/put_back_block.py": "9faa0b833cf90d474cbf75c621959ce402df9f02",
    "envs/rearrange_blocks.py": "52c830f634bcb84b2b5b5a712eb9eb1a0f7efbc2",
    "envs/swap_T.py": "09a7fb5e3ca69f7ff314eb5b15ee9b509c204fe5",
    "envs/swap_blocks.py": "78f4708d0689745bb8fd8fccd3739922b53d6dba",
    "policy/Mem-0/deploy_policy.py": "ccb99577faa3412e9f04e02508bdb263e0427580",
    "policy/Mem-0/source/agent/memorymatters_agent.py": "a65e7349fb15674ae949e697491afdd26ad5fe6e",
    "policy/Mem-0/source/models/execution_module/memorymatters_executor.py":
        "5e94c09f2d1049cd9fd66f5b01763f45d67204c5",
    "policy/Mem-0/source/models/execution_module/memory_bank/memory_bank.py":
        "fc765e4ce77faa910d0bc947575383870295fcb3",
}


def verify_source(root):
    for path, expected in BLOBS.items():
        contents = (root / path).read_bytes()
        digest = hashlib.sha1(b"blob %d\0" % len(contents) + contents).hexdigest()
        if digest != expected:
            raise ValueError(f"Source mismatch against {SOURCE} in {path}")


def command(task, cache, checkpoint, label="m1mix"):
    instruction = json.loads((cache / "task_instructions.json").read_text())["tasks"][task]["global_task"]
    # The upstream parser calls eval on each override. Pass literal values.
    overrides = dict(task_name=task, ckpt_setting=label, seed=0,
                     task_config="demo_clean", instruction_type="unseen",
                     execution_ckpt=str(checkpoint), state_stats_path=str(cache / "norm_stats.json"),
                     action_horizon=30, global_task=instruction)
    argv = [sys.executable, "-u", str(Path(__file__).with_name("native_rmbench_deploy.py").resolve()),
            "--config", str(cache / "deploy_policy.yml"), "--overrides"]
    for key, value in overrides.items():
        argv.extend([f"--{key}", repr(value)])
    return argv


def missing(root, checkpoint):
    issues = [str(x) for x in (
        checkpoint, root / "assets/embodiments/aloha-agilex/config.yml",
        root / "assets/objects", root / "policy/Mem-0/checkpoints/Qwen3-VL-2B-Instruct/config.json",
    ) if not x.exists()]
    for name in ("torch", "sapien", "curobo", "flash_attn", "transformers", "omegaconf"):
        if importlib.util.find_spec(name) is None:
            issues.append(name)
    if "torch" not in issues:
        import torch
        if not torch.cuda.is_available():
            issues.append("CUDA")
    if not shutil.which("ffmpeg"):
        issues.append("ffmpeg")
    return issues


def run(root, out, task, argv, released, selector=None, provenance=None):
    # The upstream agent clears ./_tmp_visual on reset. Isolate concurrent tasks.
    out.mkdir(parents=True, exist_ok=False)
    for name in ("assets", "description", "envs", "policy", "script", "task_config"):
        (out / name).symlink_to(root / name, target_is_directory=True)
    project = Path(__file__).resolve().parents[2]
    label = "selector" if selector is not None else "m1mix"
    (out / "command.json").write_text(json.dumps(dict(source=SOURCE, argv=argv,
        selector=str(selector) if selector else None), indent=2)+"\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               LD_LIBRARY_PATH=os.pathsep.join(filter(None, (str(root.parent / "graphics/lib"),
                                                             os.environ.get("LD_LIBRARY_PATH")))),
               PYTHONPATH=os.pathsep.join(map(str, (project, project / "src", root / "policy/Mem-0", root))))
    env.pop("RM_FROZEN_SELECTOR", None)
    if selector is not None:
        env["RM_FROZEN_SELECTOR"] = str(selector)
    required = {"[deploy] checkpoint loaded:", "[deploy] min/max state min"}
    failures = ("[deploy] missing keys", "[deploy] unexpected keys", "[deploy] failed to load stats",
                "[deploy] missing predictions", "[deploy] checkpoint not found", "Render Error")
    consecutive_errors = 0
    with (out / "run.log").open("w", buffering=1) as stdout, subprocess.Popen(
        argv, cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace"
    ) as child:
        for line in child.stdout:
            stdout.write(line)
            required = {tag for tag in required if tag not in line}
            if "Success rate:" in line:
                consecutive_errors = 0
                print(line.strip(), flush=True)
                stdout.flush()
            if "error occurs !" in line:
                consecutive_errors += 1
            if consecutive_errors >= 20 or any(tag in line for tag in failures):
                child.terminate()
                raise RuntimeError(f"Native evaluation stopped. See {out/'run.log'} for {line[:140]}")
        if child.wait():
            raise RuntimeError(f"Native evaluation failed. See {out/'run.log'}")
    if required:
        raise RuntimeError("Check the native model and normalization diagnostics in run.log")
    base = out / "eval_result" / task / "Mem-0/demo_clean" / label
    native, = base.glob("*/eval_log.txt")
    actual = read_log(native.read_text(), task, label)
    if list(actual) != list(released):
        raise ValueError(f"{task} feasible seed set changed. Preserve the raw log for diagnosis.")
    if provenance is not None:
        path = out / "deployment.json"
        info = json.loads(path.read_text())
        if info["arm"] != label or info["task"] != task or info["success"] is not True:
            raise ValueError("Missing or incorrect deployment receipt")
        info.update(provenance, eval_log_sha256=hashlib.sha256(native.read_bytes()).hexdigest())
        path.write_text(json.dumps(info, indent=2)+"\n")
    shutil.copyfile(native, out / "eval_log.txt")
    print(f"{task} {sum(actual.values())}/{len(actual)} successes on matched seeds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Installed RMBench tree at "+SOURCE)
    parser.add_argument("--cache", type=Path, default=Path("build/native_bench/released"))
    parser.add_argument("--checkpoint", type=Path, default=Path("build/native_bench") / CHECKPOINT)
    parser.add_argument("--out", type=Path, default=Path("build/native_bench/fifo"))
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--selector", type=Path, help="Frozen learned eviction network. Omit for FIFO.")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root, cache, ckpt = args.root.resolve(), args.cache.resolve(), args.checkpoint.resolve()
    verify_source(root)
    released, report = audit(cache)
    if json.loads(RECEIPT.read_text()) != report:
        raise ValueError("Mismatch with the pinned text release")
    selector = args.selector.resolve(strict=True) if args.selector else None
    argv = command(args.task, cache, ckpt, "selector" if selector else "m1mix")
    issues = missing(root, ckpt)
    print(json.dumps(dict(task=args.task, source=SOURCE, verified_files=len(BLOBS),
                          missing=issues, execute_requested=args.execute, argv=argv), indent=2))
    if not args.execute:
        return
    if issues:
        raise SystemExit("Cannot execute until the required runtime and assets are installed")
    digest = hashlib.sha256()
    with ckpt.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != report["released_checkpoint_sha256"]:
        raise ValueError("Reassembled Mem-0 checkpoint checksum mismatch")
    provenance = {"checkpoint_sha256": digest.hexdigest()}
    for key, name in (("config", "deploy_policy.yml"), ("stats", "norm_stats.json"),
                      ("instructions", "task_instructions.json")):
        provenance[f"{key}_sha256"] = hashlib.sha256((cache / name).read_bytes()).hexdigest()
    arguments = (root, args.out.resolve() / args.task, args.task, argv, released[args.task], selector, provenance)
    if os.getenv("SLURM_JOB_ID"):
        from scripts.evaluate.native_rmbench_resume import run_resumable
        run_resumable(run, *arguments)
    else:
        run(*arguments)


if __name__ == "__main__":
    main()
