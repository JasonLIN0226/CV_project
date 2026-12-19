"""Verify the public Mem-0 M1 logs and pair subsequent local RMBench reruns."""

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
from urllib.request import urlopen


REVISION = "cbad460ff0f6b19bd2dd20110bc1460a7b4c9931"
MODEL = "https://huggingface.co/qiuly/Mem-0-m1mix-RMBench"
SOURCE = "fbd96fc57adef6d2915034fdefbc3f85899873c2"
DEMO = "8494d9af7506cf1072184fe672843fe29b7b03f4"
RECEIPT = Path(__file__).resolve().parents[2] / "runs/original_benchmarks_20261214/m1_audit.json"
TASKS = ("put_back_block", "rearrange_blocks", "swap_blocks", "swap_T", "observe_and_pickup")
N = 100
SETTINGS = dict(task_config="demo_clean", instruction_type="unseen",
                num_episodes_per_task=N, action_horizon=30, ckpt_setting_label="m1mix",
                vllm_required=False)
CHECKPOINT = "m1_mix_final_step50000.pt"
FILES = {
    "task_instructions.json": "task_instructions.json",
    "deploy_policy.yml": "configs/deploy_policy.yml",
    "norm_stats.json": "norm_stats/norm_stats.json",
    f"{CHECKPOINT}.sha256": f"checkpoint/{CHECKPOINT}.sha256",
    "summary.md": "eval_results/summary.md",
    **{f"{t}.txt": f"eval_results/{t}/eval_log.txt" for t in TASKS},
}
ROW = re.compile(r"episode_id=(\d+), seed=(\d+), result=(Success|Fail)")


def read_log(text, task, label="m1mix"):
    lines = text.strip().splitlines()
    header = f"Eval log for {task} | Mem-0 | demo_clean | {label}"
    if len(lines) < 2 or lines[0] != header or not lines[1].startswith("Timestamp: "):
        raise ValueError(f"{task} unexpected log header")
    outcomes = {}
    for line in lines[2:]:
        if not line.strip():
            continue
        match = ROW.fullmatch(line.strip())
        if not match or int(match[1]) != len(outcomes):
            raise ValueError(f"{task} invalid or out-of-order row {line!r}")
        seed = int(match[2])
        if seed in outcomes:
            raise ValueError(f"{task} duplicate seed {seed}")
        outcomes[seed] = int(match[3] == "Success")
    if len(outcomes) != N:
        raise ValueError(f"{task} expected {N} trials, got {len(outcomes)}")
    return outcomes


def paired(reference, other, *, draws=10000):
    if set(reference) != set(TASKS) or set(other) != set(TASKS):
        raise ValueError("Incomplete task set")
    rows = {}
    for task in TASKS:
        ref, new = reference[task], other[task]
        if ref.keys() != new.keys() or len(ref) != N:
            raise ValueError(f"{task} mismatched feasible seed set, do not subset")
        wins = sum(new[k] > ref[k] for k in ref)
        losses = sum(new[k] < ref[k] for k in ref)
        rows[task] = dict(successes=sum(new.values()), wins=wins, losses=losses,
                          ties=N-wins-losses, delta_pp=100*(wins-losses)/N)
    # Some task resets share a numeric seed. Keep them together within a draw,
    # then normalize within each task to preserve the equal-task score.
    seeds = sorted(set().union(*reference.values()))
    index = {s: i for i, s in enumerate(seeds)}
    data = {t: [(index[s], other[t][s]-v) for s, v in reference[t].items()] for t in TASKS}
    rng = random.Random(20261214)
    samples = {t: [] for t in TASKS}
    means = []
    for _ in range(draws):
        counts = [0]*len(seeds)
        for i in rng.choices(range(len(seeds)), k=len(seeds)):
            counts[i] += 1
        trial = []
        for task, entries in data.items():
            total = sum(counts[i] for i, _ in entries)
            if not total:
                break
            trial.append(100 * sum(counts[i]*d for i, d in entries)/total)
        if len(trial) == len(TASKS):
            for task, value in zip(TASKS, trial):
                samples[task].append(value)
            means.append(sum(trial)/len(trial))

    def interval(values):
        values = sorted(values)
        return [values[round(q*(len(values)-1))] for q in (0.025, 0.975)]

    return dict(tasks=rows, mean_success=sum(r["successes"] for r in rows.values())/(N*len(rows)),
                mean_delta_pp=sum(r["delta_pp"] for r in rows.values())/len(rows),
                paired_seed_bootstrap=dict(n_seeds=len(seeds), replicates=len(means),
                                           mean_delta_pp_95=interval(means),
                                           task_delta_pp_95={k: interval(v) for k, v in samples.items()}))


def audit(cache, download=False):
    provenance = {}
    for name, path in FILES.items():
        url = f"{MODEL}/resolve/{REVISION}/{path}"
        target = cache / name
        if download and not target.is_file():
            cache.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=45) as response:
                data = response.read(100_000)
            if len(data) == 100_000:
                raise ValueError(f"Unexpected file size for {path}")
            target.write_bytes(data)
        provenance[name] = dict(url=url, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    info = json.loads((cache / "task_instructions.json").read_text())
    if info["eval_settings"] != SETTINGS or set(info["tasks"]) != set(TASKS):
        raise ValueError("Unexpected evaluation protocol")
    digest, filename = (cache / f"{CHECKPOINT}.sha256").read_text().split()
    if filename != CHECKPOINT or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Unexpected checkpoint reference")
    logs, counts = {}, {}
    for task in TASKS:
        logs[task] = read_log((cache / f"{task}.txt").read_text(), task)
        count = sum(logs[task].values())
        if count/N != info["tasks"][task]["success_rate"]:
            raise ValueError(f"{task} released count disagrees with reported success")
        counts[task] = count
    total = sum(counts.values())
    rate = total/(N*len(TASKS))
    if rate != info["average_success_rate"]:
        raise ValueError("Released average disagrees with reported success")
    report = dict(source="Released evaluation logs only. No policy execution.",
                  revision=REVISION, settings=SETTINGS, released_checkpoint_sha256=digest,
                  successes_by_task=counts, successes=total, trials=N*len(TASKS),
                  mean_success=rate, files=provenance)
    return logs, report


def local_logs(root, label):
    return {t: read_log((root / t / "eval_log.txt").read_text(), t, label) for t in TASKS}


def check_command(command, task, arm, instruction):
    # Match the launcher's literal overrides. Never execute arguments from a receipt.
    argv = command["argv"]
    launchers = {"native_rmbench_deploy.py"}
    if task == "observe_and_pickup":
        launchers.add("native_rmbench_pickup.py")
    if (command["source"] != SOURCE or len(argv) != 24 or argv[1] != "-u"
            or Path(argv[2]).name not in launchers or argv[3] != "--config"
            or Path(argv[4]).name != "deploy_policy.yml" or argv[5] != "--overrides"):
        raise ValueError(f"{task} unexpected {arm} launcher or source")
    values = dict(zip(argv[6::2], argv[7::2]))
    try:
        checkpoint = ast.literal_eval(values["--execution_ckpt"])
    except (KeyError, SyntaxError, ValueError) as error:
        raise ValueError(f"{task} invalid checkpoint argument") from error
    if not isinstance(checkpoint, str) or Path(checkpoint).name != CHECKPOINT:
        raise ValueError(f"{task} unexpected execution checkpoint")
    expected = dict(task_name=task, ckpt_setting=arm, seed=0, task_config="demo_clean",
                    instruction_type="unseen", execution_ckpt=checkpoint,
                    state_stats_path=str(Path(argv[4]).with_name("norm_stats.json")),
                    action_horizon=30, global_task=instruction)
    if values != {f"--{k}": repr(v) for k, v in expected.items()}:
        raise ValueError(f"{task} {arm} protocol overrides differ from the pinned launcher")
    selector = command["selector"]
    if arm == "m1mix" and selector is not None:
        raise ValueError(f"{task} FIFO unexpectedly has a selector")
    if arm != "m1mix" and (not isinstance(selector, str) or Path(selector).name != "selector.pt"):
        raise ValueError(f"{task} missing selector path")
    return selector


def precision(info, head):
    observed = info[head]
    n_inputs = 1 if head == "predict" else 2
    dtypes = ("torch.float32", "torch.bfloat16", "torch.float16")
    inputs, param, cast = (observed[k] for k in ("input_dtypes", "parameter_dtype", "cast"))
    if (type(observed["calls"]) is not int or observed["calls"] < N or type(cast) is not bool
            or param not in dtypes or not isinstance(inputs, list) or len(inputs) != n_inputs
            or any(x not in dtypes for x in inputs)):
        raise ValueError(f"Invalid {head} calls or dtype metadata")
    if cast:
        if (param != "torch.float32" or "torch.bfloat16" not in inputs
                or "same dtype" not in observed.get("original_error", "")):
            raise ValueError(f"Unsupported {head} cast without a recorded BF16 to FP32 failure")
    elif "original_error" in observed:
        raise ValueError(f"Inconsistent {head} cast receipt")
    return dict(input_dtypes=inputs, parameter_dtype=param, cast=cast)


def deployment(folder, arm, task, instruction, hashes):
    command = json.loads((folder / "command.json").read_text())
    path = check_command(command, task, arm, instruction)
    info = json.loads((folder / "deployment.json").read_text())
    if info["success"] is not True or info["task"] != task or info["arm"] != arm:
        raise ValueError(f"{task} incomplete or mislabelled {arm} deployment")
    log = (folder / "eval_log.txt").read_bytes()
    for key, expected in dict(hashes, eval_log_sha256=hashlib.sha256(log).hexdigest()).items():
        if info.get(key) != expected:
            raise ValueError(f"{task} {arm} mismatched {key}")
    if any(not isinstance(info[k], str) or not info[k].strip() for k in ("device", "torch")):
        raise ValueError(f"{task} missing device or torch version")
    launcher = Path(command["argv"][2]).name
    if launcher == "native_rmbench_pickup.py":
        identity = json.loads((folder / "identity.json").read_text())
        wrapper = Path(__file__).resolve().parents[1] / "evaluate" / launcher
        if (identity["command"] != command or not identity["fixed_seeds"]
                or "expert_replay" not in info or
                identity["method"][launcher] != hashlib.sha256(wrapper.read_bytes()).hexdigest()):
            raise ValueError("Inconsistent pickup replay wrapper provenance")
    runtime = dict(device=info["device"], torch=info["torch"], launcher=launcher,
                   predict=precision(info, "predict"), predict_action=precision(info, "predict_action"))
    # Native M1 reads once initially, then observes every action of each 30-step chunk.
    calls = info["predict_action"]["calls"]
    observations = info["predict"]["calls"]
    if calls < 2*N or observations != N + 30*calls:
        raise ValueError(f"{task} {arm} incompatible observation and action counts")
    if path is None:
        if "selector_sha256" in info or "drop_counts" in info:
            raise ValueError(f"{task} unexpected selector in FIFO deployment")
    else:
        counts = info["drop_counts"]
        if (not isinstance(counts, list) or len(counts) != 31
                or any(type(c) is not int or c < 0 for c in counts)
                or sum(counts) != observations - 30*N):
            raise ValueError(f"{task} incomplete selector overflow counts")
        if not re.fullmatch("[a-f0-9]{64}", info["selector_sha256"]):
            raise ValueError(f"{task} invalid selector digest")
    return path, runtime, info, read_log(log.decode(), task, arm)


def training_receipt(folder, digest, hashes):
    fit = json.loads((folder / "fit.json").read_text())
    dev = json.loads((folder / "dev.json").read_text())
    manifest = (folder / "manifest.json").read_bytes()
    data = json.loads(manifest)
    recorded, file = (folder / "selector.sha256").read_text().strip().split(maxsplit=1)
    expected = dict(hashes, source=SOURCE, release=REVISION)
    if (recorded != digest or Path(file).name != "selector.pt" or fit["selector_sha256"] != digest
            or dev["selector_sha256"] != digest or fit["budget"] != 30 or fit["train_queries"] <= 0
            or hashlib.sha256(manifest).hexdigest() != fit["data_sha256"]
            or data["demo_revision"] != DEMO or data["source"] != expected):
        raise ValueError("Trained selector or training data provenance mismatch")
    checkpoints = dev["checkpoints"]
    if not checkpoints or any(not math.isfinite(r["overall"]["selector"]) for r in checkpoints):
        raise ValueError("Invalid development action errors")
    best = min(checkpoints, key=lambda r: (r["overall"]["selector"], r["epoch"]))
    if (best["checkpoint_sha256"] != digest or best["epoch"] != fit["selected_epoch"]
            or best["epoch"] != dev["selected_epoch"] or not 1 <= best["epoch"] <= fit["epochs"]):
        raise ValueError("Selector differs from the development-selected checkpoint")
    return dict(selector_sha256=digest, epoch=best["epoch"], seed=fit["seed"],
                data_sha256=fit["data_sha256"], train_queries=fit["train_queries"])


def expert_results(info, seeds):
    records = info["expert_replay"]
    key = f"{info['task']} {info['arm']} expert replay"
    if not isinstance(records, list) or len(records) != N:
        raise ValueError(f"{key} requires all {N} scheduled checks")
    for r, seed in zip(records, seeds):
        if (not isinstance(r, dict) or type(r.get("seed")) is not int or r["seed"] != seed
                or type(r.get("feasible")) is not bool):
            raise ValueError(f"{key} invalid or out of order at scheduled seed {seed}")
        if "expert_error" in r and (info["task"] != "observe_and_pickup" or r["feasible"]
                                    or r["expert_error"] != "target_pose cannot be None for move action."):
            raise ValueError(f"{key} unexpected diagnostic error for seed {seed}")
    return [r["feasible"] for r in records]


def expert_counts(a, b):
    return dict(expert_fifo_successes=sum(a), expert_selector_successes=sum(b),
                expert_fifo_only=sum(x and not y for x, y in zip(a, b)),
                expert_selector_only=sum(y and not x for x, y in zip(a, b)),
                expert_discordant=sum(x != y for x, y in zip(a, b)))


def verified_pair(cache, released, report, fifo, candidate, label="selector", training=None):
    from scripts.evaluate.native_rmbench_trace import compare_traces

    if report != json.loads(RECEIPT.read_text()) or label != "selector":
        raise ValueError("Expected pinned Mem-0 release and native selector arm")
    instructions = json.loads((cache / "task_instructions.json").read_text())["tasks"]
    hashes = dict(checkpoint_sha256=report["released_checkpoint_sha256"],
                  config_sha256=report["files"]["deploy_policy.yml"]["sha256"],
                  stats_sha256=report["files"]["norm_stats.json"]["sha256"],
                  instructions_sha256=report["files"]["task_instructions.json"]["sha256"])
    ref, new, tasks, selectors = {}, {}, {}, set()
    replay = None
    for task in TASKS:
        instruction = instructions[task]["global_task"]
        _, a, first, ref[task] = deployment(fifo / task, "m1mix", task, instruction, hashes)
        path, b, second, new[task] = deployment(candidate / task, label, task, instruction, hashes)
        if list(ref[task]) != list(released[task]) or list(new[task]) != list(released[task]):
            raise ValueError(f"{task} feasible seed set or order mismatch")
        if replay is None:
            replay = "expert_replay" in first
        if any(("expert_replay" in info) != replay for info in (first, second)):
            raise ValueError(f"{task} mixed expert replay and native filtering protocols")
        for key in a:
            if a[key] != b[key]:
                raise ValueError(f"{task} mismatched {key} runtime or cast")
        if first["trace"]["task"] != task or second["trace"]["task"] != task:
            raise ValueError(f"{task} incorrect trace task")
        trace = compare_traces(first["trace"], second["trace"], expected_seeds=list(released[task]))
        if not trace["ok"] or trace["mismatches"] or trace["episodes"] != N or trace["queries"] != 2*N:
            raise ValueError(f"{task} pre-eviction parity failed: {trace['mismatches'][:3]}")
        selectors.add((path, second["selector_sha256"]))
        tasks[task] = dict(runtime=a, trace=trace, fifo_log_sha256=first["eval_log_sha256"],
                           selector_log_sha256=second["eval_log_sha256"],
                           fifo_calls=first["predict_action"]["calls"],
                           selector_calls=second["predict_action"]["calls"],
                           drop_counts=second["drop_counts"])
        if replay:
            left = expert_results(first, released[task])
            right = expert_results(second, released[task])
            tasks[task]["expert_replay"] = dict(fifo=left, selector=right, **expert_counts(left, right))
            if a["launcher"] == "native_rmbench_pickup.py":
                tasks[task]["missing_grasp"] = {
                    arm:[r["seed"] for r in receipt["expert_replay"] if "expert_error" in r]
                    for arm, receipt in (("fifo", first), ("selector", second))
                }
    if len(selectors) != 1:
        raise ValueError("Expected one trained selector across all five tasks")
    path, digest = selectors.pop()
    if training is None:
        match = re.fullmatch(r"selector-(\d+)", Path(path).parent.name)
        if not match:
            raise ValueError("Cannot infer the training job. Supply --training with its receipts.")
        training = candidate.resolve().parent.parent / "train" / match[1]
    trained = training_receipt(training, digest, hashes)
    mode = "published_seed_replay" if replay else "native_expert_filter"
    return ref, new, dict(source=SOURCE, **hashes, training=trained, tasks=tasks, seed_protocol=mode)


def comparison_rows(released, fifo, candidate, result):
    intervals = result["paired_seed_bootstrap"]
    for key in (*TASKS, "all"):
        tasks = TASKS if key == "all" else (key,)
        n = N * len(tasks)
        def total(values):
            return sum(sum(values[t].values()) for t in tasks)

        counts = {v: sum(result["tasks"][t][v] for t in tasks) for v in ("wins", "losses", "ties")}
        if key == "all":
            delta, interval = result["mean_delta_pp"], intervals["mean_delta_pp_95"]
        else:
            delta, interval = result["tasks"][key]["delta_pp"], intervals["task_delta_pp_95"][key]
        pubs, baseline, learned = map(total, (released, fifo, candidate))
        yield dict(task=key, pairs=n, released_successes=pubs, fifo_successes=baseline,
                   selector_successes=learned, released_rate=pubs/n, fifo_rate=baseline/n,
                   selector_rate=learned/n, **counts, delta_pp=delta,
                   ci95_low_pp=interval[0], ci95_high_pp=interval[1])


def write_comparison(out, released, fifo, candidate, report):
    result = report["candidate_minus_rerun"]
    protocol = report["paired_protocol"]
    train, tasks = protocol["training"], protocol["tasks"]
    rows = list(comparison_rows(released, fifo, candidate, result))
    replay = protocol["seed_protocol"] == "published_seed_replay"
    if replay:
        for r in rows:
            names = TASKS if r["task"] == "all" else (r["task"],)
            checks = [tasks[t]["expert_replay"] for t in names]
            r.update(expert_counts([x for c in checks for x in c["fifo"]],
                                   [x for c in checks for x in c["selector"]]))
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / "paired_seeds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        extra = ["expert_fifo_feasible", "expert_selector_feasible"] if replay else []
        writer.writerow(["task", "episode_id", "seed", "released", "fifo", "selector", "selector_minus_fifo", *extra])
        for t in TASKS:
            for i, (seed, published) in enumerate(released[t].items()):
                a, b = fifo[t][seed], candidate[t][seed]
                flags = [int(tasks[t]["expert_replay"][arm][i]) for arm in ("fifo", "selector")] if replay else []
                writer.writerow([t, i, seed, published, a, b, b-a, *flags])

    lines = [
        "# Mem-0 M1 on the released RMBench resets",
        "",
        "The primary contrast is learned eviction minus a fresh FIFO rerun. "
        "Both arms use the same frozen execution policy. The released success counts provide a reproduction check.",
        "",
        "| Task | Pairs | Released | FIFO | Selector | Wins | Losses | Ties | Change (pp) | Paired 95% interval (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = "All tasks" if r["task"] == "all" else r["task"].replace("_", " ").title()
        rates = " | ".join(f"{100*r[k+'_successes']/r['pairs']:.1f}%" for k in ("released", "fifo", "selector"))
        lines.append(f"| {name} | {r['pairs']} | {rates} | {r['wins']} | {r['losses']} | {r['ties']} | "
                     f"{r['delta_pp']:+.2f} | [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}] |")
    boot = result["paired_seed_bootstrap"]
    reproduction = report["rerun_minus_release"]
    lines.extend([
        "",
        f"FIFO changed by {reproduction['mean_delta_pp']:+.2f} percentage points versus the released logs. "
        "A win means only the selector succeeded. A loss means only FIFO succeeded.",
        "",
        f"The descriptive intervals resample {boot['n_seeds']} shared numeric seeds "
        f"{boot['replicates']:,} times, retaining all tasks for each sampled seed. "
        "Each task has equal weight. Zero discordant pairs yield a zero-width interval. "
        "These reproduction resets and one training run cannot establish performance on fresh resets or training seeds.",
        "",
    ])
    if replay:
        lines.extend([
            "## Local expert checks on fixed seeds",
            "",
            "**All 500 published task–seed pairs count toward policy success.** Each arm replayed the "
            "published seed order and ran the local expert once per seed. The expert's verdict never "
            "removed or replaced an episode. This bypasses the native feasibility filter. "
            "Local physics or planning differences can make a published reset fail this check.",
            "",
            "The columns below describe expert feasibility during each run. "
            "Discordant pairs are resets where the two local expert checks disagreed.",
            "",
            "| Task | Checks per arm | Expert successes during FIFO | During selector | FIFO only | Selector only | Discordant |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in rows:
            name = "All tasks" if r["task"] == "all" else r["task"].replace("_", " ").title()
            lines.append(f"| {name} | {r['pairs']} | {r['expert_fifo_successes']} | "
                         f"{r['expert_selector_successes']} | {r['expert_fifo_only']} | "
                         f"{r['expert_selector_only']} | {r['expert_discordant']} |")
        lines.append("")
        missing = tasks["observe_and_pickup"].get("missing_grasp")
        if missing is not None:
            lines.extend([
                "On Observe and Pick Up the diagnostic expert could not find a grasp pose on "
                f"{len(missing['fifo'])} FIFO resets and {len(missing['selector'])} selector resets. "
                "These count as failed expert checks. Each policy still attempted the reset and received "
                "the simulator's own outcome. The audit lists the affected seeds.", ""])
    lines.extend([
        "## Matched deployment",
        "",
        f"One training run used seed {train['seed']}. Development action error selected epoch {train['epoch']}. "
        f"The selector SHA-256 was `{train['selector_sha256']}`.",
        "",
        "| Task | GPU | Classifier cast | Action cast | Early queries checked | Trace warnings | FIFO calls | Selector calls | Non-FIFO drops / overflows |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for t, row in tasks.items():
        env, trace, drops = row["runtime"], row["trace"], row["drop_counts"]
        casts = " | ".join("BF16 to FP32" if env[k]["cast"] else "None" for k in ("predict", "predict_action"))
        lines.append(f"| {t.replace('_', ' ').title()} | {env['device']} | {casts} | {trace['queries']} | "
                     f"{len(trace['warnings'])} | {row['fifo_calls']} | {row['selector_calls']} | "
                     f"{sum(drops[1:])} / {sum(drops)} |")
    lines.extend([
        "",
        "GPU model, PyTorch version, head dtypes and casts matched within every task. "
        "The trace checks reset contents, random generator state and actions at queries 0 and 30. "
        "A drop can first affect query 60. "
        "Later trajectories can diverge and require different numbers of action calls.",
    ])
    warnings = [w for row in tasks.values() for w in row["trace"]["warnings"]]
    if any("enumeration" in w for w in warnings):
        lines.extend(["", "Object files were enumerated in different orders. The selected objects matched."])
    if any("enumeration" not in w for w in warnings):
        lines.extend(["", "**Small numerical differences occurred before the first affected query.** "
                      "They passed the 1e-5 absolute tolerance on pose components and normalized actions "
                      "but could grow in closed-loop simulation. "
                      "Interpret small changes cautiously. Per-seed details are in the audit."])
    lines.extend(["", "[Task summaries](paired.csv) · [Matched trials](paired_seeds.csv) · [Audit](m1_audit.json)", ""])
    (out / "metrics.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/native_bench/released"))
    parser.add_argument("--download", action="store_true", help="Fetch missing public text files only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rerun", type=Path, help="Native FIFO run with <task>/eval_log.txt")
    parser.add_argument("--candidate", type=Path, help="Selector run with <task>/eval_log.txt")
    parser.add_argument("--candidate-label", default="selector")
    parser.add_argument("--training", type=Path, help="Override the inferred train/<job> receipt directory")
    args = parser.parse_args()
    if args.candidate and not args.rerun:
        parser.error("A paired selector comparison requires a fresh local FIFO rerun")
    if args.training and not args.candidate:
        parser.error("--training requires --candidate")
    if args.rerun and (args.out / "m1_audit.json").resolve() == RECEIPT.resolve():
        parser.error("Use a separate run directory to preserve the pinned release audit")
    released, report = audit(args.cache, args.download)
    if args.rerun:
        if args.candidate:
            rerun, candidate, protocol = verified_pair(args.cache, released, report, args.rerun,
                                                       args.candidate, args.candidate_label, args.training)
            report["source"] = ("Top-level counts describe the public M1 logs. "
                                "The paired contrast uses the verified FIFO and selector deployments.")
            report["paired_protocol"] = protocol
        else:
            rerun = local_logs(args.rerun, "m1mix")
        report["rerun_minus_release"] = paired(released, rerun)
        if args.candidate:
            report["candidate_minus_rerun"] = paired(rerun, candidate)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "m1_seeds.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["task", "episode_id", "seed", "released_success"])
        for task, outcomes in released.items():
            for i, (seed, success) in enumerate(outcomes.items()):
                writer.writerow([task, i, seed, success])
    (args.out / "m1_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    if args.candidate:
        write_comparison(args.out, released, rerun, candidate, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("files", "paired_protocol")}, indent=2))


if __name__ == "__main__":
    main()
