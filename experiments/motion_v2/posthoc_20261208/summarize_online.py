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
  A  own-label validation CE minimum, ties -> earliest step (the 17925 rule
     restricted to these steps).  The CE is the one online_eval.py recorded
     with each evaluated snapshot, so it always belongs to the evaluated
     weights;
  A_original  the same criterion on 17925's own grid 0,100,...,1000 ("原规则"
     exactly as 17925 applied it), from the snapshot run's history.json; its
     choice is compared with 17925's selected_step and reported from this
     analysis's online runs, or from 17925's own online raw losses when the
     chosen steps were not evaluated here but equal 17925's;
  B  online validation position MSE (3 readers x h3/h6) minimum, cross-fitted:
     the 96 pairs are sorted by sha256(json [20261208, pair_id]) and split
     48/48; the step chosen on one half is reported on the other half, then
     the halves are swapped and combined.  B is computed within each interval;
     "B_transfer" also reports long gap with the step chosen on all 96
     ordinary pairs (disjoint pairs);
  C  privileged contrast only: maximum hidden-type keep-correct rate of the
     offline metric (offline_metrics.py), never used for anything else.  It
     needs --offline-metrics and --snapshots: the offline report must name
     that snapshot run (run_config sha256) and every evaluated snapshot must be
     in it (snapshot file sha256, CE, run kind).
An identity mismatch stops the summary; a missing input is written as an
explicit "missing_input" entry (and a warning), never silently left out.

Trajectory diagnostics use the compact traces and episodes.npz written by
online_eval.py: a "new-segment frame" is a frame whose ``sufficient`` flag is
true (step34_data.py:320: visible and t_c <= t <= end).  Time axis: the
deletion decision at clock c is made when frame c-4 leaves recent4
(step34_core.online_kept, arrival = clock - 4); end-relative fields use that
leaving frame, *_clock_* fields keep the clock.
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
RECENT = 4  # step34_core.online_kept: at clock c the frame c-4 leaves recent4 and enters the B=2 candidate pool
ORIGINAL_GRID = tuple(range(0, 1001, 100))  # 17925 validated and selected every 100 updates, step 0 included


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


def rule_inputs(runs, snapshots_dir, offline_path):
    """Inputs of rules A and C, tied by hash to the snapshots that online_eval.py evaluated.

    Every snapshot run JSON of online_eval.py records snapshot_sha256, own_validation_label_cross_entropy and
    snapshot_run_kind.  All --online folders and both intervals must agree on them (one snapshot run).  Returns
    (CE per arm and step, offline keep-correct rates or None, missing-input reasons per rule, provenance record).
    """
    identity, missing = {}, []
    for interval_name, runs_i in runs.items():
        for name, run in runs_i.items():
            info = run["info"]
            if info.get("kind") != "snapshot":
                continue
            ident = (info.get("snapshot_sha256"), info.get("own_validation_label_cross_entropy"),
                     info.get("snapshot_run_kind"))
            if any(value is None for value in ident):
                missing.append(f"{interval_name}/{name}")
                continue
            key = (f"{info.get('architecture', 'set')}_{info['label']}_seed{info['seed']}", int(info["step"]))
            if identity.setdefault(key, ident) != ident:
                raise ValueError(f"{interval_name}/{name}: another snapshot than the other runs of {key[0]} step {key[1]}")
    kinds = sorted({ident[2] for ident in identity.values()})
    if len(kinds) > 1:
        raise ValueError("the evaluated snapshots come from different snapshot runs: " + ", ".join(kinds))
    problems = {"A": [], "C": []}
    if missing:
        text = (f"{len(missing)} evaluated snapshot run(s) carry no snapshot identity (snapshot_sha256, "
                f"own_validation_label_cross_entropy, snapshot_run_kind), e.g. {missing[0]}")
        problems["A"].append(text)
        problems["C"].append(text)
    ce = {}
    for (arm, step), (_, value, _) in identity.items():
        ce.setdefault(arm, {})[step] = float(value)
    record = {"evaluated_snapshots_with_identity": len(identity), "snapshot_runs_without_identity": len(missing),
              "snapshot_run_kind": kinds, "rule_A_ce_source": "own_validation_label_cross_entropy of each evaluated run"}
    config_sha = None
    if snapshots_dir is None:
        problems["C"].append("--snapshots not given: the offline metrics cannot be tied to the evaluated snapshots")
    else:
        config_sha = sha256_file(snapshots_dir / "run_config.json")
        histories = {}
        for (arm, step), (sha, value, kind) in sorted(identity.items()):
            if arm not in histories:
                path = snapshots_dir / "arms" / arm / "history.json"
                histories[arm] = json.loads(path.read_text()) if path.is_file() else None
            history = histories[arm]
            row = None if history is None else next((r for r in history["validation"] if int(r["step"]) == step), None)
            if row is None or history.get("run_kind") != kind or row.get("snapshot_sha256") != sha \
                    or row.get("own_validation_label_cross_entropy") != value:
                raise ValueError(f"--snapshots {snapshots_dir}: {arm} step {step} is not the snapshot that "
                                 "online_eval.py evaluated")
        record["snapshots"] = {"folder": str(snapshots_dir), "run_config_sha256": config_sha,
                               "evaluated_snapshots_matched": len(identity)}
    offline = None
    if offline_path is None:
        problems["C"].append("--offline-metrics not given")
    else:
        data = json.loads(offline_path.read_text())
        offline_config_sha = data.get("inputs", {}).get("snapshot_run_config_sha256")
        if config_sha is not None and offline_config_sha != config_sha:
            raise ValueError("--offline-metrics was computed on another snapshot run than --snapshots")
        per_arm = data["ce_recomputed_from_metric_logits"]["per_arm"]
        for (arm, step), (_, value, kind) in sorted(identity.items()):
            logged = per_arm.get(arm, {}).get(str(step), {}).get("logged")
            if data.get("run_kind") != kind or logged != value:
                raise ValueError(f"--offline-metrics: {arm} step {step} is not the snapshot that online_eval.py evaluated")
        offline = {arm: {step: v["a_two_new_segment"]["keep_correct_pair_rate"] for step, v in entry["steps"].items()}
                   for arm, entry in data["students_per_arm"].items()}
        record["offline_metrics"] = {"file": str(offline_path), "sha256": sha256_file(offline_path),
                                     "run_kind": data.get("run_kind"), "snapshot_run_config_sha256": offline_config_sha,
                                     "evaluated_snapshots_matched": len(identity)}
    return ce, offline, problems, record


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


def missing_input(reasons):
    return {"status": "missing_input", "reasons": list(reasons)}


def original_rule(snapshots_dir, reference_dir, labels):
    """Rule A exactly as 17925 applied it ("原规则"): strict own-label validation CE minimum over steps
    0,100,...,1000, earliest step on ties (17925 checkpoint_rule), read from the history.json of the snapshot run
    that was evaluated (rule_inputs has tied those histories to the evaluated snapshots).  Returns
    ({arm: record}, None) or (None, reason)."""
    if snapshots_dir is None:
        return None, "--snapshots not given: the CE histories of the evaluated snapshot run are needed"
    selected_17925 = None
    if reference_dir is not None:
        summary = json.loads((Path(reference_dir) / "students" / "summary.json").read_text())
        selected_17925 = {arm: int(entry["selected_step"]) for arm, entry in summary["arms"].items()}
    out = {}
    for label in labels:
        for seed in SEEDS:
            arm = f"set_{label}_seed{seed}"
            path = Path(snapshots_dir) / "arms" / arm / "history.json"
            if not path.is_file():
                return None, f"no history.json for {arm} in --snapshots"
            values = {int(r["step"]): float(r["own_validation_label_cross_entropy"])
                      for r in json.loads(path.read_text())["validation"]}
            lacking = [s for s in ORIGINAL_GRID if s not in values]
            if lacking:
                return None, f"{arm}: no own-label validation CE at step {lacking[0]}"
            step = first_min([(s, values[s]) for s in ORIGINAL_GRID])
            out[arm] = {"selected_step": step, "own_validation_label_cross_entropy": values[step],
                        "selected_step_17925": None if selected_17925 is None else selected_17925.get(arm)}
    return out, None


def all_snapshot_picks(snapshots_dir, offline, label, evaluated_steps):
    """Rules A and C over every saved snapshot step, not only the steps evaluated online (no GPU needed: own CE
    from history.json, keep-correct rates from offline_metrics.json).  Lists the picked steps that have not been
    evaluated online, i.e. what a further online batch would have to cover."""
    per_seed = {}
    for seed in SEEDS:
        arm = f"set_{label}_seed{seed}"
        record = {}
        path = None if snapshots_dir is None else Path(snapshots_dir) / "arms" / arm / "history.json"
        if path is not None and path.is_file():
            rows = sorted((r for r in json.loads(path.read_text())["validation"] if r.get("snapshot_saved")),
                          key=lambda r: int(r["step"]))
            if rows:
                record["A_step"] = first_min([(int(r["step"]), float(r["own_validation_label_cross_entropy"]))
                                              for r in rows])
                record["A_candidate_steps"] = [int(r["step"]) for r in rows]
        if offline is not None and arm in offline:
            rates = sorted((int(step), value) for step, value in offline[arm].items())
            record["C_step"] = first_max(rates)
            record["C_keep_correct_at_step"] = dict(rates)[record["C_step"]]
        per_seed[str(seed)] = record
    picked = sorted({record[k] for record in per_seed.values() for k in ("A_step", "C_step") if k in record})
    return {"per_seed": per_seed, "picked_steps": picked, "evaluated_online_ordinary": list(evaluated_steps),
            "picked_but_not_evaluated_online": [s for s in picked if s not in evaluated_steps]}


def load_17925_student(reference_dir, interval_name, label, pair_ids):
    """17925's online raw losses of its exported set/<label> students (run axis = seeds 17, 29, 43), restricted to
    the pairs of this analysis (all 96 unless a smoke test); None if unavailable or the pair ids differ."""
    if reference_dir is None:
        return None
    path = Path(reference_dir) / "online" / interval_name / "raw_losses" / f"student_set_{label}.npz"
    if not path.is_file():
        return None
    pairs = len(pair_ids)
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(np.asarray(f["pair_ids"][:pairs]).astype(str), np.asarray(pair_ids).astype(str)):
            raise ValueError(f"17925 {interval_name}/{path.name}: pair ids differ from this analysis")
        return [{"feature": f["feature"][i][:, :pairs], "position": f["position"][i][:, :pairs],
                 "success": f["success"][i][:pairs]} for i in range(len(SEEDS))]


def selection_rules(metrics, runs, label, ce, offline, problems, indices_by_interval, overlap,
                    original=None, original_problem=None, reference_dir=None):
    """ce: {arm: {step: own CE}} of the evaluated snapshots; offline: keep-correct rates or None; problems: missing
    inputs per rule ("A", "C"); overlap: pairs shared by the ordinary and long-gap intervals (None if unknown);
    original / original_problem: output of original_rule(); reference_dir: 17925 gpu folder or None."""
    result = {}
    ordinary_steps = available_steps(runs.get("ordinary", {}), label)
    shared = ("pair overlap with the ordinary validation pairs not computed (ordinary interval absent)"
              if overlap is None else f"{overlap} pair(s) shared with the ordinary validation pairs")
    for interval_name, runs_i in runs.items():
        steps = available_steps(runs_i, label)
        if not steps:
            continue
        indices = indices_by_interval[interval_name]
        pair_ids = next(iter(runs_i.values()))["arrays"]["pair_ids"]
        half = half_split(list(pair_ids))
        reported_on = ("these ordinary validation pairs" if interval_name == "ordinary"
                       else f"the long-gap validation pairs ({shared})")
        rules = {}
        # Rule A
        key = "A_own_label_validation_ce_min"
        lacking = [f"set_{label}_seed{seed} step {s}" for seed in SEEDS for s in steps
                   if s not in ce.get(f"set_{label}_seed{seed}", {})]
        if problems["A"] or lacking:
            rules[key] = missing_input(problems["A"] or [f"no recorded CE for {lacking[0]}"])
        else:
            chosen, arrays = {}, []
            for seed in SEEDS:
                values = ce[f"set_{label}_seed{seed}"]
                step = first_min([(s, values[s]) for s in steps])
                chosen[str(seed)] = step
                arrays.append(runs_i[snapshot_name(label, seed, step)]["arrays"])
            rules[key] = dict(table_row(metrics, "rule_A", pair_level(arrays), indices), selected_step_per_seed=chosen,
                              selection_data="own-label validation CE recorded with each evaluated snapshot "
                                             "(17925 labels/validation, ordinary validation parents)",
                              reported_on=reported_on,
                              candidate_steps="the snapshot steps evaluated online in this interval (finer than "
                                              "17925's 100-step grid); see A_original_rule_17925_grid")
        # Rule A on 17925's own grid ("原规则" exactly as applied in 17925)
        key = "A_original_rule_17925_grid"
        if original is None:
            rules[key] = missing_input([original_problem or "original-rule inputs not available"])
        else:
            chosen = {str(seed): original[f"set_{label}_seed{seed}"]["selected_step"] for seed in SEEDS}
            chosen_17925 = {str(seed): original[f"set_{label}_seed{seed}"]["selected_step_17925"] for seed in SEEDS}
            arrays, source = None, None
            if all(chosen[str(seed)] in steps for seed in SEEDS):
                arrays = [runs_i[snapshot_name(label, seed, chosen[str(seed)])]["arrays"] for seed in SEEDS]
                source = "online runs of the selected snapshots (this analysis)"
            elif reference_dir is not None and chosen == chosen_17925:
                arrays = load_17925_student(reference_dir, interval_name, label, list(pair_ids))
                source = ("17925 online raw losses of its exported students (selected at the same steps; the "
                          "selected steps are not all among the evaluated snapshot steps)")
            if arrays is None:
                rules[key] = missing_input([f"selected steps {chosen} are not all evaluated online here and differ "
                                            f"from 17925's {chosen_17925} (or no --reference-17925)"])
            else:
                rules[key] = dict(table_row(metrics, "rule_A_original", pair_level(arrays), indices),
                                  selected_step_per_seed=chosen, selected_step_17925=chosen_17925,
                                  same_steps_as_17925=chosen == chosen_17925, source=source,
                                  candidate_steps=list(ORIGINAL_GRID),
                                  selection_data="own-label validation CE of the snapshot run's history at steps "
                                                 "0,100,...,1000 (17925 checkpoint_rule: strict minimum, earliest tie)",
                                  reported_on=reported_on)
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
                    "half1_pair_ids": [str(p) for p, h in zip(pair_ids, half) if h == 1]},
            selection_data="online position MSE of this interval's validation episodes (future positions), "
                           "cross-fitted: chosen on one half of the pairs, reported on the other half",
            reported_on=reported_on,
            caution="rule B uses the future positions of the validation episodes to choose the step; validation "
                    "only, no confirmation set")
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
                table_row(metrics, "rule_B_transfer", pair_level(arrays), indices), selected_step_per_seed=chosen,
                selection_data="online position MSE (future positions) of all ordinary validation pairs",
                reported_on=reported_on)
        # Rule C (privileged contrast)
        key = "C_hidden_type_keep_correct_max_privileged"
        lacking = [] if offline is None else [
            f"set_{label}_seed{seed} step {s}" for seed in SEEDS for s in steps
            if str(s) not in offline.get(f"set_{label}_seed{seed}", {})]
        if problems["C"] or offline is None or lacking:
            rules[key] = missing_input(problems["C"] or [f"no offline rate for {lacking[0]}"])
        else:
            chosen, arrays = {}, []
            for seed in SEEDS:
                rates = offline[f"set_{label}_seed{seed}"]
                step = first_max([(s, rates[str(s)]) for s in steps])
                chosen[str(seed)] = step
                arrays.append(runs_i[snapshot_name(label, seed, step)]["arrays"])
            where = ("selected and reported on the same pairs (the parent sets come from these ordinary validation "
                     "pairs)" if interval_name == "ordinary" else
                     f"selected on the ordinary validation parent sets, reported on the long-gap validation pairs "
                     f"({shared})")
            rules[key] = dict(
                table_row(metrics, "rule_C", pair_level(arrays), indices), selected_step_per_seed=chosen,
                selection_data="offline keep-correct rate on the ordinary validation two-new-segment parent sets "
                               "(17925 labels/validation; hidden parent types)",
                reported_on=reported_on,
                caution="privileged contrast only: uses hidden parent types; " + where)
        result[interval_name] = {"steps_considered": steps, "rules": rules}
    return result


# ----------------------------------------------------------------------------- trajectory diagnostics

def trajectory(arrays, meta):
    """One row per episode run.  The decision at clock c concerns the frame a = c - 4 that leaves recent4
    (step34_core.online_kept); end-relative fields use a - end, *_clock_* fields keep c - end (= a - end + 4)."""
    offsets = arrays["decision_offsets"]
    clocks, pools, deleted = arrays["decision_clock"], arrays["decision_pool"], arrays["decision_deleted"]
    rows = []
    for e in range(len(offsets) - 1):
        suff = np.asarray(meta["sufficient"][e], bool)
        end, query = int(meta["end"][e]), int(meta["query"][e])
        last = query - RECENT                                    # frames 0..query-4 enter the B=2 candidate pool
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        c = np.asarray(clocks[lo:hi], np.int64)
        p = np.asarray(pools[lo:hi], np.int64).reshape(-1, 3)
        d = np.asarray(deleted[lo:hi], np.int64)
        arrival = c - RECENT                                     # the frame leaving recent4 at this decision
        after = arrival > end                                    # occluded frames leaving recent4 (gap of them)
        new_in_pool = suff[p].sum(axis=1)
        mixed = (new_in_pool >= 1) & (new_in_pool <= 2)          # a wrong choice can lose a new-segment frame
        lost_new = suff[d]
        errors = mixed & lost_new                                # deleted a new frame while an old one was there
        kept_new = new_in_pool - lost_new                        # new-segment frames kept after each decision
        count = np.concatenate([[0], np.cumsum(suff)])
        upto = max(0, min(last, len(suff) - 1) + 1)
        still_to_come = count[upto] - count[np.clip(arrival + 1, 0, upto)]  # new-segment frames after this arrival
        feasible = bool(count[upto] >= 2)                        # >= 2 new-segment frames ever enter the pool
        irrecoverable = feasible & (kept_new + still_to_come < 2)

        def first(mask, values):
            hits = np.flatnonzero(mask)
            return None if hits.size == 0 else int(values[hits[0]])

        # holding two: both kept frames are new-segment frames once frame `end` has entered the pool
        at_end = np.flatnonzero(arrival <= end)
        if at_end.size:
            i = int(at_end[-1])
            kept_end = set(int(t) for t in p[i]) - {int(d[i])}
        else:
            kept_end = set(range(min(end, last) + 1))
        holding = len(kept_end) == 2 and all(bool(suff[t]) for t in kept_end)
        post_decisions = post_loss = 0
        if holding:                                              # each post-end pool: 2 new + 1 occluded frame
            for i in np.flatnonzero(after):
                post_decisions += 1
                if suff[d[i]]:
                    post_loss = 1                                # lost a new-segment frame: cannot succeed any more
                    break
        final = (set(int(t) for t in p[-1]) - {int(d[-1])}) if len(c) else set(range(min(1, last) + 1))
        rows.append({
            "decisions": int(len(c)), "gap": query - end - RECENT, "query_minus_end": query - end,
            "decisions_after_end": int(after.sum()), "decisions_after_end_clock_axis": int((c > end).sum()),
            "mixed_decisions": int(mixed.sum()), "mixed_decisions_after_end": int((mixed & after).sum()),
            "mixed_decisions_after_end_clock_axis": int((mixed & (c > end)).sum()),
            "errors": int(errors.sum()), "errors_after_end": int((errors & after).sum()),
            "first_new_segment_deletion_minus_end": first(lost_new, arrival - end),
            "first_new_segment_deletion_clock_minus_end": first(lost_new, c - end),
            "first_new_segment_deleted_frame_minus_end": first(lost_new, d - end),
            "first_error_minus_end": first(errors, arrival - end),
            "first_error_clock_minus_end": first(errors, c - end),
            "feasible": feasible, "first_irrecoverable_minus_end": first(irrecoverable, arrival - end),
            "holding_two_new_after_end": holding, "post_end_decisions_while_holding_two": post_decisions,
            "post_end_loss_while_holding_two": post_loss,
            "trace_success": len(final) == 2 and all(bool(suff[t]) for t in final),
            "pool_max_is_not_clock_minus_4": int((p.max(axis=1) != arrival).sum()) if len(c) else 0})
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
    success = np.concatenate([np.asarray(s).reshape(-1) for s in success_list]).astype(bool)
    if len(success) != len(rows):
        raise ValueError("success flags and traces cover different episode runs")

    def ratio(numerator, denominator):
        return None if denominator == 0 else float(numerator / denominator)

    def share(values, test):
        return float(np.mean([v is not None and test(v) for v in values]))

    def total(key, where=None):
        return sum(r[key] for r in rows if where is None or where(r))

    first_new = [r["first_new_segment_deletion_minus_end"] for r in rows]
    first_new_clock = [r["first_new_segment_deletion_clock_minus_end"] for r in rows]
    first_err = [r["first_error_minus_end"] for r in rows]
    first_lost = [r["first_irrecoverable_minus_end"] for r in rows]
    holding = np.array([r["holding_two_new_after_end"] for r in rows], bool)
    gap = np.array([r["gap"] for r in rows], np.float64)
    trace_success = np.array([r["trace_success"] for r in rows], bool)
    # Survival decomposition (replaces accuracy**mixed_decisions, whose exponent depended on the outcome).
    # Holding two new-segment frames after the decision whose leaving frame is `end` is measured; after it every
    # decision has 2 new + 1 occluded candidate, and success needs all `gap` of them to delete the occluded one.
    counted = total("post_end_decisions_while_holding_two", lambda r: r["holding_two_new_after_end"])
    lost = total("post_end_loss_while_holding_two", lambda r: r["holding_two_new_after_end"])
    keep = None if counted == 0 else 1.0 - lost / counted
    survival = {
        "measured_success": float(success.mean()),
        "share_holding_two_new_after_end": float(holding.mean()),
        "success_given_holding_two": float(success[holding].mean()) if holding.any() else None,
        "share_lost_up_to_end": float((~holding).mean()),
        "share_lost_after_end": float((holding & ~success).mean()),
        "post_end_keep_rate": keep, "post_end_decisions_counted": int(counted), "post_end_losses": int(lost),
        "model_success_given_holding_two":
            float(np.mean(keep ** gap[holding])) if keep is not None and holding.any() else None,
        "model_success": float(np.mean(holding * keep ** gap)) if keep is not None else None,
    }
    return {"episode_runs": len(rows), "online_success_rate": float(success.mean()),
            "decisions_per_episode": describe([r["decisions"] for r in rows]),
            "gap_occluded_frames_leaving_recent4_after_end": describe([r["gap"] for r in rows]),
            "decisions_after_end_until_query": describe([r["decisions_after_end"] for r in rows]),
            "decisions_after_end_until_query_clock_axis": describe([r["decisions_after_end_clock_axis"] for r in rows]),
            "mixed_decisions_per_episode": describe([r["mixed_decisions"] for r in rows]),
            "mixed_decisions_after_end": describe([r["mixed_decisions_after_end"] for r in rows]),
            "mixed_decisions_after_end_clock_axis": describe([r["mixed_decisions_after_end_clock_axis"] for r in rows]),
            "per_mixed_decision_accuracy": ratio(total("mixed_decisions") - total("errors"), total("mixed_decisions")),
            "per_mixed_decision_accuracy_up_to_end": ratio(
                total("mixed_decisions") - total("mixed_decisions_after_end") - total("errors") + total("errors_after_end"),
                total("mixed_decisions") - total("mixed_decisions_after_end")),
            "per_mixed_decision_accuracy_after_end": ratio(
                total("mixed_decisions_after_end") - total("errors_after_end"), total("mixed_decisions_after_end")),
            "episodes_with_any_error": float(np.mean([r["errors"] > 0 for r in rows])),
            "first_new_segment_deletion_minus_end": describe(first_new),
            "first_new_segment_deletion_clock_minus_end": describe(first_new_clock),
            "first_new_segment_deleted_frame_minus_end":
                describe([r["first_new_segment_deleted_frame_minus_end"] for r in rows]),
            "share_with_a_new_segment_deletion": share(first_new, lambda v: True),
            "share_first_new_segment_deletion_at_or_before_end": share(first_new, lambda v: v <= 0),
            "share_first_new_segment_deletion_at_or_before_end_clock_axis": share(first_new_clock, lambda v: v <= 0),
            "first_error_minus_end": describe(first_err),
            "first_error_clock_minus_end": describe([r["first_error_clock_minus_end"] for r in rows]),
            "share_first_error_at_or_before_end": share(first_err, lambda v: v <= 0),
            "first_irrecoverable_minus_end": describe(first_lost),
            "share_irrecoverable_at_or_before_end": share(first_lost, lambda v: v <= 0),
            "share_infeasible_episode_runs": float(np.mean([not r["feasible"] for r in rows])),
            "survival_decomposition": survival,
            "consistency": {
                "decisions_whose_pool_max_is_not_clock_minus_4": int(total("pool_max_is_not_clock_minus_4")),
                "episode_runs_whose_success_flag_differs_from_the_trace": int((trace_success != success).sum()),
                "successes_without_holding_two_new_after_end": int((success & ~holding).sum())},
            "definitions": {
                "time_axis": "the deletion decision at clock c is made when frame c-4 leaves recent4 "
                             "(step34_core.online_kept: arrival = clock - 4); *_minus_end = that leaving frame - end; "
                             "*_clock_minus_end = clock - end (= leaving frame - end + 4)",
                "after_end": "decisions whose leaving frame is after end: one per occluded frame that leaves recent4 "
                             "before the query, gap = query - end - 4 of them; the *_clock_axis variants count "
                             "clock > end (= gap + 4, including the last four segment frames leaving recent4)",
                "mixed_decision": "the 3 candidates hold 1 or 2 new-segment frames",
                "error": "a mixed decision that deletes a new-segment frame",
                "first_new_segment_deletion": "first decision that deletes a new-segment frame, including forced "
                                              "deletions from pools of three new-segment frames",
                "first_irrecoverable": "first decision after which kept new-segment frames + new-segment frames still "
                                       "to leave recent4 before the query < 2 (never for a successful run)",
                "holding_two_new_after_end": "both kept frames are new-segment frames after the decision whose leaving "
                                             "frame is end (clock end + 4); every success holds two",
                "post_end_keep_rate": "pooled over runs holding two: share of post-end decisions (2 new + 1 occluded "
                                      "candidate) that delete the occluded frame, counted up to and including the "
                                      "first loss",
                "model_success": "mean over episode runs of holding_two x post_end_keep_rate**gap: measured survival "
                                 "to end times a model of independent post-end decisions; compare with "
                                 "measured_success and success_given_holding_two"}}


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
    if summary.get("warnings"):
        lines += ["## warnings", ""] + [f"- {text}" for text in summary["warnings"]] + [""]
    for interval_name, block in summary["intervals"].items():
        check = block.get("attention_sanity_check")
        lines += [f"## {interval_name}", ""]
        if check is not None:
            versus = check.get("vs_17925_raw_losses")
            lines += [f"attention sanity check: passed={check['passed']}, success={check['success_rate']:.4f}, "
                      f"h3 position MSE={check['position_mse_h3_mean']:.8f}"
                      + ("" if versus is None else f", vs 17925 raw losses: success equal={versus['success_equal']}, "
                                                    f"max rel diff={versus['max_rel_diff']:.3g}"), ""]
        lines += ["| method | step | success | pos MSE h3 (x1e-3) | pos MSE h6 (x1e-3) | feat MSE h3 | feat MSE h6 |",
                  "|---|---|---|---|---|---|---|"]
        for row in block["table"]:
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                row["method"], row.get("step", ""), fmt(row["success"], 3), fmt(row["position_mse_h3"], 2, 1e3),
                fmt(row["position_mse_h6"], 2, 1e3), fmt(row["feature_mse_h3"], 4), fmt(row["feature_mse_h6"], 4)))
        lines.append("")
    lines += ["## selection rules (4.3)", "",
              "| label | interval | rule | step per seed (17/29/43) | success | pos MSE h3 (x1e-3) | pos MSE h6 (x1e-3) |",
              "|---|---|---|---|---|---|---|"]
    for label, by_interval in summary["selection_rules"].items():
        for interval_name, block in by_interval.items():
            for rule, row in block["rules"].items():
                if row.get("status") == "missing_input":
                    lines.append(f"| {label} | {interval_name} | {rule} | missing input: "
                                 f"{'; '.join(row['reasons'])} | | | |")
                    continue
                picked = row.get("selected_step_per_seed")
                if picked is not None:
                    steps = "/".join(str(picked[str(seed)]) for seed in SEEDS)
                else:  # rule B: step used on half 0 | half 1
                    picked = row["selected_steps_per_seed"]
                    steps = "/".join(f"{picked[str(seed)]['step_used_on_half0_chosen_on_half1']}|"
                                     f"{picked[str(seed)]['step_used_on_half1_chosen_on_half0']}" for seed in SEEDS)
                lines.append(f"| {label} | {interval_name} | {rule} | {steps} | {fmt(row['success'], 3)} | "
                             f"{fmt(row['position_mse_h3'], 2, 1e3)} | {fmt(row['position_mse_h6'], 2, 1e3)} |")
    lines.append("")
    picks = summary.get("selection_rules_all_saved_snapshots") or {}
    if picks:
        lines += ["## rules A and C over all saved snapshots (no online evaluation needed to pick)", "",
                  "| label | A step per seed (17/29/43) | C step per seed (17/29/43) | picked but not evaluated online |",
                  "|---|---|---|---|"]
        for label, block in picks.items():
            a = "/".join(str(block["per_seed"][str(s)].get("A_step", "-")) for s in SEEDS)
            c = "/".join(str(block["per_seed"][str(s)].get("C_step", "-")) for s in SEEDS)
            lines.append(f"| {label} | {a} | {c} | {block['picked_but_not_evaluated_online']} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="post-hoc online summary (CPU only)")
    parser.add_argument("--online", type=Path, nargs="+", required=True, help="online_eval.py output folder(s)")
    parser.add_argument("--snapshots", type=Path, default=None,
                        help="snapshots.py output folder that online_eval.py evaluated (identity check; rule C)")
    parser.add_argument("--offline-metrics", type=Path, default=None,
                        help="offline_metrics.py JSON of that snapshot folder (rule C)")
    parser.add_argument("--reference-17925", type=Path, default=None, help="17925 gpu folder (consistency checks)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    metrics = load_metrics_module()
    runs, episodes = load_runs(args.online)
    if not runs:
        raise ValueError("no runs found")
    # Rule A/C inputs are checked against the evaluated snapshots before anything is written.
    ce, offline, problems, rule_record = rule_inputs(runs, args.snapshots, args.offline_metrics)
    for rule, reasons in problems.items():
        if reasons:
            print(f"WARNING: selection rule {rule} is written as missing_input: " + "; ".join(reasons), file=sys.stderr)
    overlap = None
    if "ordinary" in episodes and "long_gap" in episodes:
        overlap = len({str(p) for p in episodes["ordinary"]["pair_ids"]} & {str(p) for p in episodes["long_gap"]["pair_ids"]})
    online_configs = []
    warnings = [f"selection rule {rule} written as missing_input" for rule, reasons in problems.items() if reasons]
    for root in args.online:
        config_path = Path(root) / "run_config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else None
        planned = list(config.get("runs", [])) if config else []
        finished = sorted(f"{interval}/{p.stem}" for interval in INTERVALS
                          for p in (Path(root) / "runs" / interval).glob("*.json")) \
            if (Path(root) / "runs").is_dir() else []
        attempts = sorted(Path(root).glob("status_attempt_*.json"),
                          key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
        latest = json.loads(attempts[-1].read_text()) if attempts else None
        sanity = {}
        for path in attempts:  # the latest attempt that checked an interval wins
            sanity.update(json.loads(path.read_text()).get("attention_sanity", {}))
        missing = sorted(set(planned) - set(finished))
        online_configs.append({"folder": str(root), "run_config_sha256": sha256_file(config_path) if config else None,
                               "snapshots": config.get("snapshots") if config else None,
                               "smoke_test_only": config.get("smoke_test_only") if config else None,
                               "planned_runs": len(planned), "finished_runs": len(finished),
                               "missing_runs": missing, "attempts": len(attempts),
                               "latest_attempt_status": None if latest is None else latest.get("status"),
                               "online_eval_attention_sanity": sanity or None})
        if missing:
            warnings.append(f"{root}: {len(missing)} planned run(s) not finished, e.g. {missing[0]} "
                            f"(latest attempt status {None if latest is None else latest.get('status')})")
    args.out.mkdir(parents=True, exist_ok=False)

    full = {i: (next(iter(r.values()))["arrays"]["success"].shape[0] == metrics.PAIRS) for i, r in runs.items()}
    indices_by_interval = {i: (metrics._indices(901) if full[i] else None) for i in runs}
    summary = {"note": NOTE, "purpose": "post-hoc plan 4.2/4.3 online summary", "inputs": {
                   "online": [str(p) for p in args.online], "online_run_configs": online_configs,
                   "snapshots": str(args.snapshots) if args.snapshots else None,
                   "offline_metrics": str(args.offline_metrics) if args.offline_metrics else None,
                   "offline_metrics_sha256": sha256_file(args.offline_metrics) if args.offline_metrics else None,
                   "reference_17925": str(args.reference_17925) if args.reference_17925 else None,
                   "selection_rule_inputs": rule_record,
                   "selection_rule_missing_inputs": {rule: reasons for rule, reasons in problems.items() if reasons},
                   "ordinary_long_gap_pair_overlap": overlap},
               "conventions": {"aggregation": "siblings, then readers and student seeds; success: siblings then seeds",
                               "bootstrap": "step34_metrics._indices(901): 2000 pair draws, percentile 95%, shared indices",
                               "comparison_sign": "positive = candidate better (higher success, lower MSE)"},
               "intervals": {}, "consistency_with_17925": consistency(runs, args.reference_17925),
               "test_or_confirmation_data_opened": False}
    labels = sorted({run["info"]["label"] for r in runs.values() for run in r.values() if run["info"].get("kind") == "snapshot"})
    original, original_problem = original_rule(args.snapshots, args.reference_17925, labels) if labels else (None, None)
    summary["original_rule_17925_grid"] = {"rule": "strict own-label validation CE minimum over steps 0,100,...,1000, "
                                                   "earliest tie (17925 checkpoint_rule)",
                                           "per_arm": original, "missing_input": original_problem}
    for interval_name, runs_i in runs.items():
        indices = indices_by_interval[interval_name]
        meta = episodes[interval_name]
        block = {"pairs": int(next(iter(runs_i.values()))["arrays"]["success"].shape[0]), "table": [],
                 "per_seed": {}, "comparisons": [], "trajectory": {}, "reference_17925_students": {}}
        pv = {}
        if "baseline_attention" in runs_i:
            a = runs_i["baseline_attention"]["arrays"]
            pv["attention"] = pair_level([a])
            block["table"].append(table_row(metrics, "baseline/attention", pv["attention"], indices, {"step": ""}))
            block["trajectory"]["baseline/attention"] = trajectory_summary([a], meta, [a["success"]])
        # 17925's own students (original rule, preregistered result) on the same pairs, for reference
        pair_ids = list(next(iter(runs_i.values()))["arrays"]["pair_ids"])
        summary_17925 = None
        if args.reference_17925 is not None:
            summary_17925 = json.loads((Path(args.reference_17925) / "students" / "summary.json").read_text())
        for label in labels:
            arrays = load_17925_student(args.reference_17925, interval_name, label, pair_ids)
            if arrays is None:
                continue
            steps_17925 = "/".join(str(summary_17925["arms"][f"set_{label}_seed{seed}"]["selected_step"]) for seed in SEEDS)
            key = f"17925/student/set/{label}"
            pv[key] = pair_level(arrays)
            block["table"].append(table_row(metrics, key, pv[key], indices, {"step": "17925 original rule " + steps_17925}))
            block["reference_17925_students"][key] = {"selected_step_per_seed": steps_17925,
                                                      "source": f"17925 online/{interval_name}/raw_losses/student_set_{label}.npz"}
        for label in labels:
            for step in available_steps(runs_i, label):
                arrays = [runs_i[snapshot_name(label, seed, step)]["arrays"] for seed in SEEDS]
                key = f"student/set/{label}@{step}"
                pv[key] = pair_level(arrays)
                block["table"].append(table_row(metrics, f"student/set/{label}", pv[key], indices, {"step": step}))
                block["per_seed"][key] = per_seed(runs_i, label, step)
                block["trajectory"][key] = trajectory_summary(arrays, meta, [a["success"] for a in arrays])
        # label x step with some seeds missing: left out of every table and rule above, so listed here
        present = {}
        for run in runs_i.values():
            info = run["info"]
            if info.get("kind") == "snapshot":
                present.setdefault((info["label"], int(info["step"])), set()).add(int(info["seed"]))
        block["dropped_label_steps_missing_seeds"] = [
            {"label": label, "step": step, "seeds_present": sorted(seeds), "seeds_missing": sorted(set(SEEDS) - seeds)}
            for (label, step), seeds in sorted(present.items()) if seeds != set(SEEDS)]
        if block["dropped_label_steps_missing_seeds"]:
            first = block["dropped_label_steps_missing_seeds"][0]
            warnings.append(f"{interval_name}: {len(block['dropped_label_steps_missing_seeds'])} label x step left out "
                            f"because seeds are missing, e.g. {first['label']}@{first['step']} {first['seeds_missing']}")
        # attention sanity check (task doc 4.2.2): ordinary success 100%, h3 position MSE 0.00914680
        if "baseline_attention" in runs_i:
            a = runs_i["baseline_attention"]["arrays"]
            check = {"success_rate": float(np.asarray(a["success"]).mean()),
                     "position_mse_h3_mean": float(np.asarray(a["position"], np.float64)[..., 0].mean())}
            row = ((summary["consistency_with_17925"] or {}).get(interval_name) or {}).get("baseline_attention")
            if row is not None:
                check["vs_17925_raw_losses"] = {
                    "success_equal": row["success_equal"], "feature_bitwise_equal": row["feature"]["bitwise_equal"],
                    "position_bitwise_equal": row["position"]["bitwise_equal"],
                    "max_rel_diff": max(row["feature"]["max_rel_diff"], row["position"]["max_rel_diff"])}
            else:
                warnings.append(f"{interval_name}: attention not compared with 17925 raw losses (no --reference-17925)")
            if interval_name == "ordinary" and block["pairs"] == metrics.PAIRS:
                check["task_doc_expectation"] = {"success_rate": 1.0, "position_mse_h3": 0.00914680}
                check["matches_task_doc"] = (check["success_rate"] == 1.0
                                             and round(check["position_mse_h3_mean"], 8) == 0.00914680)
            check["passed"] = bool(check.get("matches_task_doc", True) and (
                row is None or (row["success_equal"] and check["vs_17925_raw_losses"]["max_rel_diff"] <= 1e-3)))
            block["attention_sanity_check"] = check
            if not check["passed"]:
                warnings.append(f"{interval_name}: attention sanity check failed: {check}")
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
            fa17925 = "17925/student/set/future_attention"
            if label != "future_attention" and fa17925 in pv:
                block["comparisons"].append(comparison(metrics, key, fa17925 + " (original rule)", pv[key],
                                                       pv[fa17925], indices))
        summary["intervals"][interval_name] = block
    inconsistent = [f"{i}/{method}" for i, block in summary["intervals"].items()
                    for method, t in block["trajectory"].items() if any(t["consistency"].values())]
    if inconsistent:  # online_eval.py traces always give 0 here
        warnings.append(f"trajectory consistency counters are nonzero for {len(inconsistent)} method(s), "
                        f"e.g. {inconsistent[0]}")
    summary["selection_rules"] = {label: selection_rules(metrics, runs, label, ce, offline, problems,
                                                         indices_by_interval, overlap, original, original_problem,
                                                         args.reference_17925)
                                  for label in labels}
    summary["selection_rules_all_saved_snapshots"] = {
        label: all_snapshot_picks(args.snapshots, offline, label, available_steps(runs.get("ordinary", {}), label))
        for label in labels}
    if indices_by_interval.get("ordinary") is not None or indices_by_interval.get("long_gap") is not None:
        idx = metrics._indices(901)
        summary["bootstrap_indices_sha256"] = metrics._sha_array(idx)
        if args.reference_17925 is not None:
            ref = json.loads((Path(args.reference_17925) / "online" / "ordinary" / "summary.json").read_text())
            summary["bootstrap_indices_equal_17925"] = summary["bootstrap_indices_sha256"] == ref["bootstrap"]["indices_sha256"]
            if not summary["bootstrap_indices_equal_17925"]:
                warnings.append("bootstrap indices differ from 17925's")
    summary["warnings"] = warnings
    for text in warnings:
        print("WARNING: " + text, file=sys.stderr)
    write_json_new(args.out / "online_summary.json", summary)
    (args.out / "online_tables.md").open("x", encoding="utf-8").write(markdown(summary))
    files = {name: sha256_file(args.out / name) for name in ("online_summary.json", "online_tables.md")}
    write_json_new(args.out / "status.json", {
        "note": NOTE, "status": "completed" if not warnings else "completed_with_warnings", "warnings": warnings,
        "files_sha256": files, "online_folders": online_configs,
        "bootstrap_indices_sha256": summary.get("bootstrap_indices_sha256"),
        "attention_sanity_passed": {i: b.get("attention_sanity_check", {}).get("passed")
                                    for i, b in summary["intervals"].items()},
        "test_or_confirmation_data_opened": False,
        "hidden_parent_types_use": "analysis only: offline metrics and the privileged rule C contrast; never a model "
                                   "input, never used by rules A, A_original or B"})
    with (args.out / "SHA256SUMS").open("x", encoding="utf-8") as handle:
        for name in ("online_summary.json", "online_tables.md", "status.json"):
            handle.write(f"{sha256_file(args.out / name)}  {name}\n")
    print(json.dumps({"intervals": {i: len(b["table"]) for i, b in summary["intervals"].items()},
                      "consistency": {i: {n: (r["feature"]["bitwise_equal"], r["position"]["bitwise_equal"],
                                              r["success_equal"], r["position"]["max_rel_diff"])
                                          for n, r in rows.items()}
                                      for i, rows in (summary["consistency_with_17925"] or {}).items()}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
