"""事后探索性分析，未预登记。

CPU-only summary of online_eval.py outputs (post-hoc plan 4.2 points 3-4 and 4.3).

Statistics follow step34_metrics.summarize_online: losses [seed, reader, pair,
sibling, horizon] are averaged over siblings first, then over the three readers
and the three student seeds; success [seed, pair, sibling] over siblings, then
seeds.  Intervals are percentile 95% intervals from 2000 pair-bootstrap draws
with seed 901, using step34_metrics._indices / _interval unchanged; the same
indices are shared by every method, metric and comparison.  Ordinary and long
gap are reported separately.  A method enters the tables only when all three
seed runs exist.

Selection rules (4.3), each applied per arm (label x seed) over the steps that
were evaluated online:
  A  own-label validation CE minimum (the snapshot run's own history), ties ->
     earliest step (the 17925 rule restricted to these steps);
  B  online validation position MSE (3 readers x h3/h6) minimum, cross-fitted:
     the 96 pairs are sorted by sha256(json [20261208, pair_id]) and split
     48/48; the step chosen on one half is reported on the other half, then
     the halves are swapped and combined.  B is computed within each interval;
     "B_transfer" also reports long gap with the step chosen on all 96
     ordinary pairs (disjoint pairs);
  C  privileged contrast only: maximum hidden-type keep-correct rate of the
     offline metric (offline_metrics.py), never used for anything else.

Trajectory diagnostics use the compact traces and episodes.npz written by
online_eval.py: a "new-segment frame" is a frame whose ``sufficient`` flag is
true (step34_data.py:320: visible and t_c <= t <= end).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
NOTE = "事后探索性分析，未预登记"
HERE = Path(__file__).resolve().parent
MOTION = HERE.parent
SEEDS = (17, 29, 43)
HORIZONS = (3, 6)
INTERVALS = ("ordinary", "long_gap")
SPLIT_SALT = 20261208


def load_metrics_module():
    key = "_posthoc_summary_step34_metrics"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, MOTION / "step34_metrics.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


# ----------------------------------------------------------------------------- loading

def load_runs(online_dirs):
    """{interval: {name: {"arrays": {...}, "info": {...}}}} merged over attempts/batches."""
    runs, episodes = {}, {}
    for root in online_dirs:
        for interval in INTERVALS:
            folder = Path(root) / "runs" / interval
            if not folder.is_dir():
                continue
            with np.load(folder / "episodes.npz", allow_pickle=False) as f:
                meta = {k: f[k] for k in f.files}
            if interval in episodes:
                if any(not np.array_equal(episodes[interval][k], v) for k, v in meta.items()):
                    raise ValueError("episode metadata differs between online folders")
            episodes[interval] = meta
            for path in sorted(folder.glob("*.json")):
                info = json.loads(path.read_text())
                npz = folder / (info["name"] + ".npz")
                if sha256_file(npz) != info["npz_sha256"]:
                    raise ValueError("run file hash differs: " + str(npz))
                with np.load(npz, allow_pickle=False) as f:
                    arrays = {k: f[k] for k in f.files}
                previous = runs.setdefault(interval, {}).get(info["name"])
                if previous is not None and previous["info"]["npz_sha256"] != info["npz_sha256"]:
                    raise ValueError("the same run differs between folders: " + info["name"])
                runs[interval][info["name"]] = {"arrays": arrays, "info": info, "folder": str(folder)}
    return runs, episodes


def snapshot_name(label, seed, step):
    return f"set_{label}_seed{seed}_step{step:04d}"


def available_steps(runs_i, label):
    steps = set()
    for name, run in runs_i.items():
        info = run["info"]
        if info.get("kind") == "snapshot" and info.get("label") == label:
            steps.add(int(info["step"]))
    return sorted(s for s in steps if all(snapshot_name(label, seed, s) in runs_i for seed in SEEDS))


# ----------------------------------------------------------------------------- statistics

def pair_level(arrays_list):
    """Arrays of runs (seed order) -> pair-level values, step34_metrics convention."""
    feature = np.stack([a["feature"] for a in arrays_list]).astype(np.float64)   # [S,3,P,2,2]
    position = np.stack([a["position"] for a in arrays_list]).astype(np.float64)
    success = np.stack([a["success"] for a in arrays_list])                       # [S,P,2]
    return {"feature": feature.mean(axis=3).mean(axis=(0, 1)),                    # [P,2]
            "position": position.mean(axis=3).mean(axis=(0, 1)),
            "success": success.mean(axis=2).mean(axis=0),                         # [P]
            "position_joint": position.mean(axis=3).mean(axis=(0, 1)).mean(axis=1)}  # [P] (h3,h6 mean)


def interval(metrics, values, indices):
    if indices is None:  # smoke test: fewer than 96 pairs, no bootstrap
        return {"mean": float(values.mean()), "ci95": None, "pairs": int(len(values))}
    return metrics._interval(values, indices)


def table_row(metrics, method, pv, indices, extra=None):
    row = {"method": method, "success": interval(metrics, pv["success"], indices)}
    for hi, h in enumerate(HORIZONS):
        row[f"position_mse_h{h}"] = interval(metrics, pv["position"][:, hi], indices)
        row[f"feature_mse_h{h}"] = interval(metrics, pv["feature"][:, hi], indices)
    if extra:
        row.update(extra)
    return row


def comparison(metrics, candidate, comparator, a, b, indices):
    """Positive = candidate better (higher success, lower MSE), as step34_metrics._comparison."""
    row = {"candidate": candidate, "comparator": comparator,
           "success_difference": interval(metrics, a["success"] - b["success"], indices)}
    for hi, h in enumerate(HORIZONS):
        row[f"position_mse_improvement_h{h}"] = interval(metrics, b["position"][:, hi] - a["position"][:, hi], indices)
        row[f"feature_mse_improvement_h{h}"] = interval(metrics, b["feature"][:, hi] - a["feature"][:, hi], indices)
    return row


def per_seed(runs_i, label, step):
    rows = []
    for seed in SEEDS:
        a = runs_i[snapshot_name(label, seed, step)]["arrays"]
        rows.append({"seed": seed, "success": float(a["success"].mean()),
                     "position_mse_h3": float(a["position"][..., 0].mean()),
                     "position_mse_h6": float(a["position"][..., 1].mean()),
                     "feature_mse_h3": float(a["feature"][..., 0].mean()),
                     "feature_mse_h6": float(a["feature"][..., 1].mean())})
    return rows


# ----------------------------------------------------------------------------- selection rules

def half_split(pair_ids):
    keys = [hashlib.sha256(json.dumps([SPLIT_SALT, str(p)], separators=(",", ":")).encode()).hexdigest()
            for p in pair_ids]
    order = sorted(range(len(pair_ids)), key=lambda i: keys[i])
    half = np.zeros(len(pair_ids), np.int64)
    half[order[len(order) // 2:]] = 1
    return half


def arm_position_score(arrays, mask):
    """Mean position MSE over readers, pairs in mask, siblings and both horizons."""
    return float(arrays["position"][:, mask].mean())


def compose(arrays_by_step, step_for_half, half):
    """Per-pair arrays assembled from the step chosen for each half."""
    out = {}
    for key in ("feature", "position"):
        value = np.empty_like(arrays_by_step[step_for_half[0]][key])
        for h in (0, 1):
            value[:, half == h] = arrays_by_step[step_for_half[h]][key][:, half == h]
        out[key] = value
    success = np.empty_like(arrays_by_step[step_for_half[0]]["success"])
    for h in (0, 1):
        success[half == h] = arrays_by_step[step_for_half[h]]["success"][half == h]
    out["success"] = success
    return out


def first_min(values):  # ties -> earliest (values ordered by step)
    best = min(v for _, v in values)
    return next(s for s, v in values if v == best)


def first_max(values):
    best = max(v for _, v in values)
    return next(s for s, v in values if v == best)


def selection_rules(metrics, runs, label, histories, offline, indices_by_interval):
    result = {}
    ordinary_steps = available_steps(runs.get("ordinary", {}), label)
    for interval_name, runs_i in runs.items():
        steps = available_steps(runs_i, label)
        if not steps:
            continue
        indices = indices_by_interval[interval_name]
        pair_ids = next(iter(runs_i.values()))["arrays"]["pair_ids"]
        half = half_split(list(pair_ids))
        rules = {}
        # Rule A
        chosen, arrays = {}, []
        for seed in SEEDS:
            ce = histories.get(f"set_{label}_seed{seed}")
            if ce is None or any(s not in ce for s in steps):
                chosen = None
                break
            step = first_min([(s, ce[s]) for s in steps])
            chosen[str(seed)] = step
            arrays.append(runs_i[snapshot_name(label, seed, step)]["arrays"])
        if chosen is not None:
            rules["A_own_label_validation_ce_min"] = dict(table_row(metrics, "rule_A", pair_level(arrays), indices),
                                                          selected_step_per_seed=chosen)
        # Rule B (cross-fitted within this interval)
        chosen, arrays = {}, []
        for seed in SEEDS:
            by_step = {s: runs_i[snapshot_name(label, seed, s)]["arrays"] for s in steps}
            pick = {}
            for h in (0, 1):  # choose on half h, apply to the other half
                pick[1 - h] = first_min([(s, arm_position_score(by_step[s], half == h)) for s in steps])
            chosen[str(seed)] = {"step_used_on_half0_chosen_on_half1": pick[0],
                                 "step_used_on_half1_chosen_on_half0": pick[1]}
            arrays.append(compose(by_step, pick, half))
        rules["B_online_position_mse_min_crossfit"] = dict(
            table_row(metrics, "rule_B", pair_level(arrays), indices), selected_steps_per_seed=chosen,
            halves={"rule": "sort pairs by sha256(json.dumps([20261208, pair_id])) and split 48/48",
                    "half1_pair_ids": [str(p) for p, h in zip(pair_ids, half) if h == 1]})
        # Rule B transfer: chosen on all ordinary pairs, reported on long gap
        if interval_name == "long_gap" and ordinary_steps:
            chosen, arrays = {}, []
            common = [s for s in ordinary_steps if s in steps]
            for seed in SEEDS:
                ordinary_runs = runs["ordinary"]
                step = first_min([(s, float(ordinary_runs[snapshot_name(label, seed, s)]["arrays"]["position"].mean()))
                                  for s in common])
                chosen[str(seed)] = step
                arrays.append(runs_i[snapshot_name(label, seed, step)]["arrays"])
            rules["B_transfer_chosen_on_ordinary_all_pairs"] = dict(
                table_row(metrics, "rule_B_transfer", pair_level(arrays), indices), selected_step_per_seed=chosen)
        # Rule C (privileged contrast)
        if offline is not None:
            chosen, arrays = {}, []
            for seed in SEEDS:
                rates = offline.get(f"set_{label}_seed{seed}")
                if rates is None or any(str(s) not in rates for s in steps):
                    chosen = None
                    break
                step = first_max([(s, rates[str(s)]) for s in steps])
                chosen[str(seed)] = step
                arrays.append(runs_i[snapshot_name(label, seed, step)]["arrays"])
            if chosen is not None:
                rules["C_hidden_type_keep_correct_max_privileged"] = dict(
                    table_row(metrics, "rule_C", pair_level(arrays), indices), selected_step_per_seed=chosen,
                    caution="privileged contrast: uses hidden parent types; selected and reported on the same pairs")
        result[interval_name] = {"steps_considered": steps, "rules": rules}
    return result


# ----------------------------------------------------------------------------- trajectory diagnostics

def trajectory(arrays, meta):
    offsets = arrays["decision_offsets"]
    clocks, pools, deleted = arrays["decision_clock"], arrays["decision_pool"], arrays["decision_deleted"]
    rows = []
    for e in range(len(offsets) - 1):
        suff = meta["sufficient"][e]
        end, query = int(meta["end"][e]), int(meta["query"][e])
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        c, p, d = clocks[lo:hi], pools[lo:hi], deleted[lo:hi]
        new_in_pool = suff[p].sum(axis=1) if hi > lo else np.zeros(0, np.int64)
        mixed = (new_in_pool >= 1) & (new_in_pool <= 2)          # a wrong choice can lose a new-segment frame
        lost_new = suff[d] if hi > lo else np.zeros(0, bool)
        errors = mixed & lost_new                                # deleted a new frame while an old one was there
        first_new = int(c[np.flatnonzero(lost_new)[0]]) if lost_new.any() else None
        first_error = int(c[np.flatnonzero(errors)[0]]) if errors.any() else None
        rows.append({"decisions": hi - lo, "decisions_after_end": int((c > end).sum()),
                     "mixed_decisions": int(mixed.sum()), "mixed_decisions_after_end": int((mixed & (c > end)).sum()),
                     "errors": int(errors.sum()), "first_new_segment_deletion_minus_end":
                         None if first_new is None else first_new - end,
                     "first_error_minus_end": None if first_error is None else first_error - end,
                     "query_minus_end": query - end})
    return rows


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    a = np.asarray(values, np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "q25": float(np.quantile(a, .25)), "q75": float(np.quantile(a, .75)),
            "min": float(a.min()), "max": float(a.max())}


def trajectory_summary(arrays_list, meta, success_list):
    rows = [r for arrays in arrays_list for r in trajectory(arrays, meta)]
    success = np.concatenate([np.asarray(s).reshape(-1) for s in success_list])
    mixed = sum(r["mixed_decisions"] for r in rows)
    errors = sum(r["errors"] for r in rows)
    accuracy = None if mixed == 0 else 1 - errors / mixed
    first_new = [r["first_new_segment_deletion_minus_end"] for r in rows]
    first_err = [r["first_error_minus_end"] for r in rows]
    model = None
    if accuracy is not None:
        model = float(np.mean([accuracy ** r["mixed_decisions"] for r in rows]))
    return {"episode_runs": len(rows), "online_success_rate": float(success.mean()),
            "decisions_per_episode": describe([r["decisions"] for r in rows]),
            "decisions_after_end_until_query": describe([r["decisions_after_end"] for r in rows]),
            "mixed_decisions_per_episode": describe([r["mixed_decisions"] for r in rows]),
            "mixed_decisions_after_end": describe([r["mixed_decisions_after_end"] for r in rows]),
            "per_mixed_decision_accuracy": accuracy,
            "episodes_with_any_error": float(np.mean([r["errors"] > 0 for r in rows])),
            "first_new_segment_deletion_minus_end": describe(first_new),
            "share_with_a_new_segment_deletion": float(np.mean([v is not None for v in first_new])),
            "share_first_new_segment_deletion_at_or_before_end": float(np.mean([v is not None and v <= 0 for v in first_new])),
            "first_error_minus_end": describe(first_err),
            "independent_decision_model_success": model,
            "definitions": {"mixed_decision": "the 3 candidates hold 1 or 2 new-segment frames",
                            "error": "a mixed decision that deletes a new-segment frame",
                            "independent_decision_model_success": "mean over episodes of accuracy**mixed_decisions; a rough model, not a measurement"}}


# ----------------------------------------------------------------------------- 17925 consistency

def compare_arrays(mine, theirs, pairs):
    out = {}
    for key in ("feature", "position"):
        a, b = mine[key].astype(np.float64), theirs[key][:, :pairs].astype(np.float64)
        out[key] = {"max_abs_diff": float(np.abs(a - b).max()),
                    "max_rel_diff": float((np.abs(a - b) / np.maximum(np.abs(b), 1e-12)).max()),
                    "bitwise_equal": bool(np.array_equal(mine[key], theirs[key][:, :pairs]))}
    out["success_equal"] = bool(np.array_equal(mine["success"], theirs["success"][:pairs]))
    return out


def consistency(runs, reference_dir):
    if reference_dir is None:
        return None
    checks = {}
    selected = {}
    summary = json.loads((Path(reference_dir) / "students" / "summary.json").read_text())
    for arm, entry in summary["arms"].items():
        selected[arm] = entry["selected_step"]
    for interval_name, runs_i in runs.items():
        folder = Path(reference_dir) / "online" / interval_name / "raw_losses"
        rows = {}
        for name, run in runs_i.items():
            info, arrays = run["info"], run["arrays"]
            pairs = arrays["success"].shape[0]
            target, index = None, None
            if info["kind"] == "baseline" and info["policy"] == "attention":
                target, index = "baseline_attention.npz", 0
            elif info["kind"] == "exported17925":
                arm = name[len("exported17925_"):]
                architecture, rest = arm.split("_", 1)
                label, seed = rest.rsplit("_seed", 1)
                target, index = f"student_{architecture}_{label}.npz", SEEDS.index(int(seed))
            elif info["kind"] == "snapshot":
                arm = f"set_{info['label']}_seed{info['seed']}"
                if selected.get(arm) == info["step"]:
                    target, index = f"student_set_{info['label']}.npz", SEEDS.index(info["seed"])
            if target is None:
                continue
            with np.load(folder / target, allow_pickle=False) as f:
                theirs = {"feature": f["feature"][index], "position": f["position"][index], "success": f["success"][index]}
            rows[name] = dict(compare_arrays(arrays, theirs, pairs), reference=f"17925 {interval_name}/{target}[run {index}]",
                              pairs_compared=pairs)
        checks[interval_name] = rows
    return checks


# ----------------------------------------------------------------------------- main

def fmt(cell, digits=4, scale=1.0):
    mean = cell["mean"] * scale
    if cell.get("ci95") is None:
        return f"{mean:.{digits}f}"
    lo, hi = (x * scale for x in cell["ci95"])
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def markdown(summary):
    lines = ["事后探索性分析，未预登记", ""]
    for interval_name, block in summary["intervals"].items():
        lines += [f"## {interval_name}", "",
                  "| method | step | success | pos MSE h3 (x1e-3) | pos MSE h6 (x1e-3) | feat MSE h3 | feat MSE h6 |",
                  "|---|---|---|---|---|---|---|"]
        for row in block["table"]:
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                row["method"], row.get("step", ""), fmt(row["success"], 3), fmt(row["position_mse_h3"], 2, 1e3),
                fmt(row["position_mse_h6"], 2, 1e3), fmt(row["feature_mse_h3"], 4), fmt(row["feature_mse_h6"], 4)))
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="post-hoc online summary (CPU only)")
    parser.add_argument("--online", type=Path, nargs="+", required=True, help="online_eval.py output folder(s)")
    parser.add_argument("--snapshots", type=Path, default=None, help="snapshots.py output (rule A histories)")
    parser.add_argument("--offline-metrics", type=Path, default=None, help="offline_metrics.py JSON (rule C)")
    parser.add_argument("--reference-17925", type=Path, default=None, help="17925 gpu folder (consistency checks)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    metrics = load_metrics_module()
    runs, episodes = load_runs(args.online)
    if not runs:
        raise ValueError("no runs found")
    args.out.mkdir(parents=True, exist_ok=False)

    histories = {}
    if args.snapshots is not None:
        for path in sorted((args.snapshots / "arms").glob("*/history.json")):
            history = json.loads(path.read_text())
            histories[path.parent.name] = {int(r["step"]): float(r["own_validation_label_cross_entropy"])
                                           for r in history["validation"]}
    offline = None
    if args.offline_metrics is not None:
        data = json.loads(args.offline_metrics.read_text())
        offline = {arm: {step: v["a_two_new_segment"]["keep_correct_pair_rate"] for step, v in entry["steps"].items()}
                   for arm, entry in data["students_per_arm"].items()}

    full = {i: (next(iter(r.values()))["arrays"]["success"].shape[0] == metrics.PAIRS) for i, r in runs.items()}
    indices_by_interval = {i: (metrics._indices(901) if full[i] else None) for i in runs}
    summary = {"note": NOTE, "purpose": "post-hoc plan 4.2/4.3 online summary", "inputs": {
                   "online": [str(p) for p in args.online], "snapshots": str(args.snapshots) if args.snapshots else None,
                   "offline_metrics": str(args.offline_metrics) if args.offline_metrics else None,
                   "offline_metrics_sha256": sha256_file(args.offline_metrics) if args.offline_metrics else None,
                   "reference_17925": str(args.reference_17925) if args.reference_17925 else None},
               "conventions": {"aggregation": "siblings, then readers and student seeds; success: siblings then seeds",
                               "bootstrap": "step34_metrics._indices(901): 2000 pair draws, percentile 95%, shared indices",
                               "comparison_sign": "positive = candidate better (higher success, lower MSE)"},
               "intervals": {}, "consistency_with_17925": consistency(runs, args.reference_17925),
               "test_or_confirmation_data_opened": False}
    labels = sorted({run["info"]["label"] for r in runs.values() for run in r.values() if run["info"].get("kind") == "snapshot"})
    for interval_name, runs_i in runs.items():
        indices = indices_by_interval[interval_name]
        meta = episodes[interval_name]
        block = {"pairs": int(next(iter(runs_i.values()))["arrays"]["success"].shape[0]), "table": [],
                 "per_seed": {}, "comparisons": [], "trajectory": {}}
        pv = {}
        if "baseline_attention" in runs_i:
            a = runs_i["baseline_attention"]["arrays"]
            pv["attention"] = pair_level([a])
            block["table"].append(table_row(metrics, "baseline/attention", pv["attention"], indices, {"step": ""}))
            block["trajectory"]["baseline/attention"] = trajectory_summary([a], meta, [a["success"]])
        for label in labels:
            for step in available_steps(runs_i, label):
                arrays = [runs_i[snapshot_name(label, seed, step)]["arrays"] for seed in SEEDS]
                key = f"student/set/{label}@{step}"
                pv[key] = pair_level(arrays)
                block["table"].append(table_row(metrics, f"student/set/{label}", pv[key], indices, {"step": step}))
                block["per_seed"][key] = per_seed(runs_i, label, step)
                block["trajectory"][key] = trajectory_summary(arrays, meta, [a["success"] for a in arrays])
        for key in pv:
            if not key.startswith("student/"):
                continue
            label, step = key.split("/")[2].split("@")
            init = f"student/set/{label}@0"
            if int(step) != 0 and init in pv:
                block["comparisons"].append(comparison(metrics, key, init + " (INIT)", pv[key], pv[init], indices))
            if "attention" in pv:
                block["comparisons"].append(comparison(metrics, key, "baseline/attention", pv[key], pv["attention"], indices))
            fa = f"student/set/future_attention@{step}"
            if label != "future_attention" and fa in pv:
                block["comparisons"].append(comparison(metrics, key, fa, pv[key], pv[fa], indices))
        summary["intervals"][interval_name] = block
    summary["selection_rules"] = {label: selection_rules(metrics, runs, label, histories, offline, indices_by_interval)
                                  for label in labels}
    write_json_new(args.out / "online_summary.json", summary)
    (args.out / "online_tables.md").open("x", encoding="utf-8").write(markdown(summary))
    print(json.dumps({"intervals": {i: len(b["table"]) for i, b in summary["intervals"].items()},
                      "consistency": {i: {n: (r["feature"]["bitwise_equal"], r["position"]["bitwise_equal"],
                                              r["success_equal"], r["position"]["max_rel_diff"])
                                          for n, r in rows.items()}
                                      for i, rows in (summary["consistency_with_17925"] or {}).items()}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
