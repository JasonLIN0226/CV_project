"""Verify the M1 alternative local protocol after reproducible pickup instability.

Run with python -m scripts.aggregate_results.native_rmbench_stable. This never
substitutes a reserve outcome for a missing result on the published schedule.
"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re

from scripts.aggregate_results import native_rmbench as m
from scripts.evaluate import native_rmbench_fifo as fifo
from scripts.evaluate import native_rmbench_resume as resume
from scripts.evaluate import native_rmbench_stable_pickup as stable
from scripts.evaluate.native_rmbench_trace import compare_traces


def _json(path):
    return json.loads(path.read_bytes())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pickup(folder, arm, cache, command, provenance, manifest):
    task = stable.TASK
    argv, path = command["argv"], command["selector"]
    if (command["source"] != m.SOURCE or len(argv) != 24 or Path(argv[2]).name != stable.HERE.name
            or (arm == "m1mix" and path is not None)
            or (arm == "selector" and (not isinstance(path, str) or Path(path).name != "selector.pt"))):
        raise ValueError(f"Invalid stable pickup {arm} command")
    # Rebuild the precise launcher arguments with the recorded cluster paths.
    checkpoint = ast.literal_eval(argv[17])
    if not isinstance(checkpoint, str) or Path(checkpoint).name != m.CHECKPOINT:
        raise ValueError("Wrong stable pickup execution checkpoint")
    expected = fifo.command(task, cache, checkpoint, arm)
    expected[0], expected[2] = argv[0], argv[2]
    expected[4] = str(Path(argv[4]).with_name("deploy_policy.yml"))
    expected[19] = repr(str(Path(argv[4]).with_name("norm_stats.json")))
    if argv != expected:
        raise ValueError(f"Wrong stable pickup {arm} overrides")
    info = _json(folder / "deployment.json")
    log = (folder / "eval_log.txt").read_bytes()
    required = dict(provenance, task=task, arm=arm, eval_log_sha256=hashlib.sha256(log).hexdigest())
    if info["success"] is not True or any(info.get(k) != v for k, v in required.items()):
        raise ValueError(f"Unverified stable pickup {arm} deployment or hashes")
    stable.verify_setups(info, manifest)
    runtime = {k: info[k] for k in ("device", "cuda", "torch")}
    if any(not isinstance(v, str) or not v.strip() for v in runtime.values()):
        raise ValueError("Invalid pickup runtime")
    runtime.update(launcher=stable.HERE.name, predict=m.precision(info, "predict"),
                   predict_action=m.precision(info, "predict_action"))
    calls, obs = info["predict_action"]["calls"], info["predict"]["calls"]
    if calls < 2*m.N or obs != m.N + 30*calls:
        raise ValueError("Unexpected pickup observation and action counts")
    if path is None:
        if "drop_counts" in info or "selector_sha256" in info:
            raise ValueError("Unexpected FIFO selector")
    else:
        drops = info["drop_counts"]
        if (not isinstance(drops, list) or len(drops) != 31
                or any(type(x) is not int or x < 0 for x in drops)
                or sum(drops) != obs - 30*m.N or not re.fullmatch("[0-9a-f]{64}", info["selector_sha256"])):
            raise ValueError("Invalid pickup selector or drop counts")
    return path, runtime, info, m.read_log(log.decode(), task, arm)


def _arm(folder, arm, task, cache, instruction, hashes, schedule, manifest, record):
    cmd = _json(folder / "command.json")
    identity = _json(folder / "identity.json")
    provenance, method = hashes, resume._method(cmd["selector"])
    if task == stable.TASK:
        provenance = dict(hashes, stability=record)
        method.update(stable._sources())
        result = _pickup(folder, arm, cache, cmd, provenance, manifest)
    else:
        result = m.deployment(folder, arm, task, instruction, hashes)
        if "stability" in result[2]:
            raise ValueError(f"{task} unexpected pickup stability override")
    _, _, info, log = result
    expected = dict(task=task, arm=arm, schema="native-m1-resume-v1", command=cmd,
                    method=method, provenance=provenance, seeds=schedule,
                    selector_sha256=info.get("selector_sha256"))
    if (identity["fixed_seeds"] is not True or any(identity[k] != v for k, v in expected.items())
            or list(log) != schedule or info["trace"]["task"] != task or "expert_replay" not in info):
        raise ValueError(f"{task} {arm} identity, schedule or expert replay mismatch")
    return result


def verify(cache, rerun, candidate, manifest_path, *, pickup_rerun=None, pickup_candidate=None, training=None):
    released, report = m.audit(cache)
    if report != _json(m.RECEIPT):
        raise ValueError("Published M1 release differs from pinned receipt")
    instructions = _json(cache / "task_instructions.json")["tasks"]
    hashes = dict(checkpoint_sha256=report["released_checkpoint_sha256"],
                  config_sha256=report["files"]["deploy_policy.yml"]["sha256"],
                  stats_sha256=report["files"]["norm_stats.json"]["sha256"],
                  instructions_sha256=report["files"]["task_instructions.json"]["sha256"])
    manifest, record = stable.binding(manifest_path, released[stable.TASK])
    if manifest["config_sha256"] != hashes["config_sha256"]:
        raise ValueError("Stability scan did not use the pinned policy configuration")
    if bool(pickup_rerun) != bool(pickup_candidate):
        raise ValueError("Supply both pickup task directories or neither")
    baseline, policy, tasks, selectors = {}, {}, {}, set()
    for task in m.TASKS:
        left, right = rerun/task, candidate/task
        schedule = list(released[task])
        if task == stable.TASK:
            schedule = manifest["seeds"]
            nested = Path("stable_pickup") / manifest_path.parent.name / task
            if pickup_rerun is not None:
                left, right = pickup_rerun, pickup_candidate
            elif (rerun/nested).exists() or (candidate/nested).exists():
                left, right = rerun/nested, candidate/nested
        args = task, cache, instructions[task]["global_task"], hashes, schedule, manifest, record
        _, a, first, baseline[task] = _arm(left, "m1mix", *args)
        path, b, second, policy[task] = _arm(right, "selector", *args)
        if a != b:
            raise ValueError(f"{task} mismatched device, runtime, launcher or precision")
        parity = compare_traces(first["trace"], second["trace"], expected_seeds=schedule)
        if not parity["ok"] or parity["mismatches"] or parity["episodes"] != m.N or parity["queries"] != 2*m.N:
            raise ValueError(f"{task} pre-eviction parity failed: {parity['mismatches'][:3]}")
        x, y = m.expert_results(first, schedule), m.expert_results(second, schedule)
        selectors.add((path, second["selector_sha256"]))
        tasks[task] = dict(runtime=a, trace=parity, seeds=schedule, drop_counts=second["drop_counts"],
                           expert_replay=dict(fifo=x, selector=y, **m.expert_counts(x, y)))
        for key, folder, info in (("fifo", left, first), ("selector", right, second)):
            tasks[task][key] = dict(calls=info["predict_action"]["calls"],
                missing_grasp=[r["seed"] for r in info["expert_replay"] if "expert_error" in r],
                files={name: _sha(folder/name) for name in
                       ("identity.json", "command.json", "deployment.json", "eval_log.txt")})
    if len(selectors) != 1:
        raise ValueError("Expected one trained selector across all five tasks")
    path, digest = selectors.pop()
    if training is None:
        job = re.fullmatch(r"selector-(\d+)", Path(path).parent.name)
        if not job:
            raise ValueError("Cannot infer the training job. Supply --training.")
        training = candidate.resolve().parent.parent / "train" / job[1]
    trained = m.training_receipt(training, digest, hashes)
    protocol = dict(source=m.SOURCE, release=m.REVISION, **hashes, training=trained, tasks=tasks,
                    seed_protocol="local_stability_screened_pickup", stability=record)
    return released, baseline, policy, protocol


def _counts(pairs):
    n = len(pairs)
    wins = sum(r["selector"] > r["fifo"] for r in pairs)
    losses = sum(r["selector"] < r["fifo"] for r in pairs)
    return dict(pairs=n, fifo_successes=sum(r["fifo"] for r in pairs),
                selector_successes=sum(r["selector"] for r in pairs),
                wins=wins, losses=losses, ties=n-wins-losses, delta_pp=100*(wins-losses)/n if n else None)


def _published(task, rows):
    # Worst-case completion on the original denominator. The release itself
    # supplies no information about either local policy on a rejected reset.
    observed = [r for r in rows if r["source"] == "overlap"]
    missing = sum(r["source"] == "unavailable" for r in rows)
    target = len(observed) + missing
    counts = _counts(observed)
    diff = counts["wins"]-counts["losses"]
    result = dict(task=task, **counts, target=target, missing=missing,
                  released_successes_observed=sum(r["released"] for r in observed),
                  fifo_only_vs_release=sum(r["fifo"] > r["released"] for r in observed),
                  release_only_vs_fifo=sum(r["fifo"] < r["released"] for r in observed),
                  delta_min_pp=100*(diff-missing)/target, delta_max_pp=100*(diff+missing)/target)
    for arm in ("fifo", "selector"):
        result[arm+"_min_pct"] = 100*counts[arm+"_successes"]/target
        result[arm+"_max_pct"] = 100*(counts[arm+"_successes"]+missing)/target
    return result


def summarize(released, baseline, policy, protocol, *, draws=10000):
    bootstrap = m.paired(baseline, policy, draws=draws)["paired_seed_bootstrap"]
    trials = []
    for task in m.TASKS:
        original, local = released[task], baseline[task]
        replay = protocol["tasks"][task]["expert_replay"]
        verdicts = {seed: (int(replay["fifo"][i]), int(replay["selector"][i])) for i, seed in enumerate(local)}
        for seed in list(original)+[s for s in local if s not in original]:
            source = "unavailable" if seed not in local else "overlap" if seed in original else "reserve"
            x, y = verdicts.get(seed, (None, None))
            trials.append(dict(task=task, seed=seed, source=source, released=original.get(seed),
                               fifo=local.get(seed), selector=policy[task].get(seed),
                               expert_fifo_feasible=x, expert_selector_feasible=y))
    local_rows, overlap = [], []
    for task in (*m.TASKS, "all"):
        rows = [r for r in trials if task == "all" or r["task"] == task]
        pairs = [r for r in rows if r["source"] != "unavailable"]
        interval = bootstrap["mean_delta_pp_95"] if task == "all" else bootstrap["task_delta_pp_95"][task]
        expert = m.expert_counts([r["expert_fifo_feasible"] for r in pairs],
                                 [r["expert_selector_feasible"] for r in pairs])
        counts = _counts(pairs)
        local_rows.append(dict(task=task, **counts, fifo_pct=100*counts["fifo_successes"]/len(pairs),
                               selector_pct=100*counts["selector_successes"]/len(pairs),
                               ci95_low_pp=interval[0], ci95_high_pp=interval[1], **expert))
        overlap.append(_published(task, rows))
    return dict(protocol=protocol, paired_seed_bootstrap=bootstrap, local_pairs=local_rows,
                published_overlap=overlap), trials


def _markdown(data):
    protocol = data["protocol"]
    missing = data["published_overlap"][-1]["missing"]
    scans = protocol["stability"]
    tasks = protocol["tasks"].values()
    warnings = sum(len(t["trace"]["warnings"]) for t in tasks)
    grasp = [sum(len(t[arm]["missing_grasp"]) for t in tasks) for arm in ("fifo", "selector")]
    lines = [
        "# Mem-0 M1 on local stability-screened resets",
        "",
        f"The published schedule could not be reproduced. {missing} published pickup reset(s) failed "
        "both native setup checks before action selection. Both policies repeated the complete pickup "
        "task using the first jointly stable replacements. The other four tasks retain their published seeds.",
        "",
        f"All rejected setups were {scans['excluded']}. Accepted reserve seeds were {scans['reserve']}. "
        "The fixed schedule bypasses local expert filtering. Expert checks are diagnostic only.",
        "",
        "## Local paired execution",
        "",
        "|Task|Pairs|FIFO %|Selector %|Wins / losses / ties|Change in pp [95% CI]|Expert successes FIFO / selector|Expert disagreements|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["local_pairs"]:
        lines.append(f"|{r['task']}|{r['pairs']}|{r['fifo_pct']:.1f}|{r['selector_pct']:.1f}|"
                     f"{r['wins']} / {r['losses']} / {r['ties']}|{r['delta_pp']:+.2f} "
                     f"[{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]|"
                     f"{r['expert_fifo_successes']} / {r['expert_selector_successes']}|{r['expert_discordant']}|")
    lines += [
        "",
        f"Change is selector minus local FIFO. The {data['paired_seed_bootstrap']['replicates']:,} paired "
        "bootstrap draws group shared numeric seeds and weight tasks equally. Intervals condition on one "
        "fitted selector and this reset protocol. They exclude uncertainty over training and selection of setups.",
        "",
        f"Both arms matched on setup and pre-eviction action draws within tolerance. The audit records "
        f"{warnings} trace warnings and {grasp[0]} / {grasp[1]} missing-grasp expert diagnostics "
        "(FIFO / selector). No expert verdict changes the denominator.",
        "",
        "## Published seeds only",
        "",
        "|Task|Observed / target|Release successes on overlap|Local FIFO / selector successes|Wins / losses / ties|Observed change in pp|Full-target bounds in pp|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["published_overlap"]:
        observed = "—" if not r["pairs"] else f"{r['delta_pp']:+.2f}"
        lines.append(f"|{r['task']}|{r['pairs']} / {r['target']}|{r['released_successes_observed']}|"
                     f"{r['fifo_successes']} / {r['selector_successes']}|{r['wins']} / {r['losses']} / "
                     f"{r['ties']}|{observed}|[{r['delta_min_pp']:+.2f}, {r['delta_max_pp']:+.2f}]|")
    lines += [
        "",
        "The observed change pools only executed published pairs. To bound the five-task target, each "
        "unavailable pair contributes between −1 and +1 to the observed win margin before division by 500. "
        "Task bounds divide by 100. These are missing-data bounds, separate from sampling uncertainty. "
        "They assume shared-seed outcomes carry over despite the changed execution order. "
        "Reserve trials have no release outcomes. Unexecuted local trials remain blank.",
        "",
        "Release counts refer to the retrained checkpoint’s published logs. This comparison measures "
        "executed success for a frozen robot policy. It cannot establish an advantage over other learned "
        "selectors or a causal improvement in world-model prediction.",
    ]
    return "\n".join(lines)+"\n"


def write(out, data, trials):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new or empty directory for the local stability report")
    for name, rows in (("local_pairs", data["local_pairs"]), ("published_overlap", data["published_overlap"]),
                       ("matched_trials", trials)):
        with (out/(name+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out/"metrics.md").write_text(_markdown(data))
    (out/"stable_audit.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cache", type=Path, default=Path("build/native_bench/released"))
    for key in ("rerun", "candidate", "manifest", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("pickup-rerun", "pickup-candidate", "training"):
        parser.add_argument("--"+key, type=Path)
    a = parser.parse_args()
    verified = verify(a.cache, a.rerun, a.candidate, a.manifest, pickup_rerun=a.pickup_rerun,
                      pickup_candidate=a.pickup_candidate, training=a.training)
    data, trials = summarize(*verified)
    write(a.out, data, trials)
    print((a.out/"metrics.md").read_text())


if __name__ == "__main__":
    main()
