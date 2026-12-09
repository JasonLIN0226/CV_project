"""事后探索性分析，未预登记。

Gate between post-hoc plan 4.1 (A100 snapshot retraining) and 4.2 (online
evaluation) inside one GPU job (sbatch_gpu_experiment1.sh).  The criteria were
fixed on 2026-12-09, before any A100 result of this analysis existed:

G1  every hard check of check_reproduction.py passes: recomputed normalization,
    step-0 snapshots bitwise equal to the 17925 exported INIT checkpoints,
    step-0 digests equal to the 17925 initial_state, snapshot self-consistency.
G2  own-label validation CE at steps 0,100,...,1000 differs from the 17925
    *_history.json by at most 1e-4 in every arm (task doc 4.1.3 expects CPU/GPU
    differences of order 1e-4; the same A100 stack should give 0).  A local CPU
    re-run drifted by up to 0.0097, which is why this job retrains on the A100.
G3  offline keep-correct rate on the 338 validation two-new-segment parents,
    set/local_position, mean of seeds 17/29/43: 0.92 +- 0.10 at step 100 and
    0.67 +- 0.10 at step 1000 (task doc section 1 / 4.1.4).  Those numbers came
    from a numpy replica with its own initialisation (its step-0 CE 1.0989 vs
    17925's 1.0992), so only approximate agreement is expected.
G4  set/shuffle_local_position (mean of seeds) stays at or below chance + 0.05
    (1/3 + 0.05) at every snapshot step >= 50 ("shuffle 不超过随机").

Exit 0 only if all four pass; otherwise the job stops before the online
evaluation (task doc: 对不上先停下查原因，不要往下跑).  Hidden parent types enter
only through offline_metrics.json, as analysis masks; nothing here trains or
selects a model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NOTE = "事后探索性分析，未预登记"
SEEDS = (17, 29, 43)
CE_TOLERANCE = 1e-4
G3_TARGETS = {100: 0.92, 1000: 0.67}
G3_TOLERANCE = 0.10
G4_LIMIT = 1 / 3 + 0.05


def mean_rate(offline, label, step):
    values = [offline["students_per_arm"][f"set_{label}_seed{seed}"]["steps"][str(step)]
              ["a_two_new_segment"]["keep_correct_pair_rate"] for seed in SEEDS]
    return sum(values) / len(values), values


def main(argv=None):
    parser = argparse.ArgumentParser(description="post-hoc experiment-1 gate")
    parser.add_argument("--check", type=Path, required=True, help="check_reproduction.json")
    parser.add_argument("--offline", type=Path, required=True, help="offline_metrics.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(str(args.out))
    check = json.loads(args.check.read_text())
    offline = json.loads(args.offline.read_text())
    ce = check["summary"]["i_vs_17925_validation_ce"]
    g1 = {"passed": bool(check["hard_checks_passed"]), "hard_checks": check["hard_checks"]}
    g2 = {"passed": ce["max_abs_diff_all_arms_all_steps"] <= CE_TOLERANCE, "tolerance": CE_TOLERANCE,
          "max_abs_diff_all_arms_all_steps": ce["max_abs_diff_all_arms_all_steps"],
          "step0_bitwise_equal_arms": ce["step0_bitwise_equal_arms"],
          "per_arm_max_abs_diff": ce["per_arm_max_abs_diff"]}
    g3 = {"tolerance": G3_TOLERANCE, "steps": {}}
    for step, target in G3_TARGETS.items():
        mean, values = mean_rate(offline, "local_position", step)
        g3["steps"][str(step)] = {"target": target, "mean_of_seeds": mean, "per_seed": values,
                                  "passed": abs(mean - target) <= G3_TOLERANCE}
    g3["passed"] = all(row["passed"] for row in g3["steps"].values())
    steps = sorted(int(s) for s in offline["students_per_arm"]["set_shuffle_local_position_seed17"]["steps"])
    g4 = {"limit": G4_LIMIT, "steps": {}}
    for step in steps:
        if step < 50:
            continue
        mean, values = mean_rate(offline, "shuffle_local_position", step)
        g4["steps"][str(step)] = {"mean_of_seeds": mean, "per_seed": values, "passed": mean <= G4_LIMIT}
    g4["passed"] = bool(g4["steps"]) and all(row["passed"] for row in g4["steps"].values())
    informational = {
        "selection_flips_under_original_rule": ce.get("selection_flips_under_original_rule"),
        "trained_weights_at_17925_selected_step_max_abs_diff":
            check["summary"]["ii_step0_weights_vs_17925_exported_pt"].get("cross_platform_trained_weight_max_abs_diff"),
        "run_kind": check.get("run_kind"),
    }
    passed = g1["passed"] and g2["passed"] and g3["passed"] and g4["passed"]
    report = {"note": NOTE, "purpose": "gate between 4.1 and 4.2 inside one A100 job; criteria fixed before results",
              "passed": passed, "G1_hard_checks": g1, "G2_ce_vs_17925": g2, "G3_local_position_keep_correct": g3,
              "G4_shuffle_not_above_chance": g4, "informational": informational,
              "inputs": {"check_reproduction": str(args.check), "offline_metrics": str(args.offline)}}
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"passed": passed, "G1": g1["passed"], "G2": g2["passed"], "G2_max": g2["max_abs_diff_all_arms_all_steps"],
                      "G3": {k: round(v["mean_of_seeds"], 4) for k, v in g3["steps"].items()}, "G4": g4["passed"]}),
          flush=True)
    return 0 if passed else 4


if __name__ == "__main__":
    sys.exit(main())
