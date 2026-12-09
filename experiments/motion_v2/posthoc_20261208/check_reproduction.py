"""事后探索性分析，未预登记。

Reproduction checks for one snapshots.py run (post-hoc plan 4.1).

(i)   vs job 17925 (cuda:0, torch 2.5.1+cu121): own-label validation CE at
      steps 0,100,...,1000 against the matching 17925 *_history.json; the
      difference per arm and step, max |diff| per arm and overall (also
      relative), which step the original checkpoint rule
      (step34_students.checkpoint_selection, strict min, earliest tie,
      step 0 included) would pick from the re-run's CE versus the step 17925
      picked, and the first update whose logged training loss differs.
      Informational: review finding F2 showed that a CPU run cannot be
      bit-identical to the CUDA run after the first updates.
(ii)  step-0 snapshot vs the exported 17925 .pt of every arm whose 17925
      selected step was 0 (those .pt files hold the initial weights):
      parameter-wise max |diff| and bitwise equality.  Arms with a trained
      17925 selection are compared with the 17925 ``initial_state`` digest
      instead; if their selected step is also a snapshot step, the
      cross-platform weight difference at that step is reported separately
      (informational, expected non-zero, never treated as the same weights).
(iii) self-consistency: every snapshot file is re-loaded and re-validated with
      the unchanged step34_students._validation on the same inputs/targets;
      the CE must equal the CE logged during the run bit for bit, and the
      file/state digests must match the history.
(iv)  optional --reference-fit (output of reference_fit.py on the same machine
      and build): the copied loop must reproduce the original loop bit for
      bit -- CE at 0,100,...,1000, all 1000 logged training losses and
      gradient norms, the initial weights, and the selected weights whenever
      the original rule selected a step that is also a snapshot step.

Exit status 0 if (ii) (bitwise part), (iii) and (iv, if given) all pass, else 3;
the report is written either way.  No hidden parent types and no
confirmation/test data are opened.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True


def _load_sibling(name):
    key = "_posthoc_20261208_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, str(Path(__file__).resolve().with_name(name + ".py")))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


common = _load_sibling("snapshots")
torch = common.torch
NOTE = common.NOTE
STEPS = common.ORIGINAL_VALIDATION_STEPS


def _ce_by_step(history):
    return {row["step"]: row["own_validation_label_cross_entropy"] for row in history["validation"]}


def _max_or_none(values):
    values = list(values)
    return None if not values or any(value is None for value in values) else max(values)


def compare_with_17925(recipe, mine, theirs):
    my_ce, their_ce = _ce_by_step(mine), _ce_by_step(theirs)
    rows = []
    for step in STEPS:
        a, b = my_ce[step], their_ce[step]
        rows.append({"step": step, "rerun": a, "job17925": b, "rerun_minus_17925": a - b,
                     "abs_diff": abs(a - b), "rel_abs_diff": abs(a - b) / abs(b), "bitwise_equal": a == b})
    best, selected = math.inf, None
    for step in STEPS:
        best, selected, _ = recipe.checkpoint_selection(best, selected, my_ce[step], step)
    my_train = [(row["soft_cross_entropy"], row["gradient_norm_before_clip"]) for row in mine["training"]]
    their_train = [(row["soft_cross_entropy"], row["gradient_norm_before_clip"]) for row in theirs["training"]]
    first = next((index + 1 for index, (a, b) in enumerate(zip(my_train, their_train)) if a[0] != b[0]), None)
    return {
        "steps": rows,
        "max_abs_diff_all_steps": max(row["abs_diff"] for row in rows),
        "max_abs_diff_trained_steps": max(row["abs_diff"] for row in rows if row["step"] > 0),
        "max_rel_diff_trained_steps": max(row["rel_abs_diff"] for row in rows if row["step"] > 0),
        "step0_abs_diff": rows[0]["abs_diff"], "step0_bitwise_equal": rows[0]["bitwise_equal"],
        "bitwise_equal_steps": sum(row["bitwise_equal"] for row in rows),
        "original_rule_selected_step_on_rerun_ce": selected,
        "selected_step_17925": theirs["metadata"]["selected_step"],
        "selection_flip": selected != theirs["metadata"]["selected_step"],
        "first_update_whose_logged_training_loss_differs": first,
        "max_abs_logged_training_loss_diff": max(abs(a[0] - b[0]) for a, b in zip(my_train, their_train)),
    }


def _load_state(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def _weight_difference(a, b):
    if set(a) != set(b) or any(a[key].shape != b[key].shape for key in a):
        return {"same_tensor_names": False, "max_abs_diff": None, "bitwise_equal": False}
    per = {key: float((a[key].double() - b[key].double()).abs().max().item()) for key in sorted(a)}
    return {"same_tensor_names": True, "per_tensor_max_abs_diff": per, "max_abs_diff": max(per.values()),
            "bitwise_equal": all(a[key].dtype == b[key].dtype and torch.equal(a[key], b[key]) for key in a)}


def compare_weights(recipe, snapshots_dir, students_dir, name, mine, theirs):
    folder = snapshots_dir / "arms" / name
    step0 = _load_state(folder / "snapshot_step0000.pt")["model"]
    selected = theirs["metadata"]["selected_step"]
    result = {"selected_step_17925": selected,
              "step0_state_digest_equals_17925_initial_state":
                  recipe._state_record(step0) == theirs["metadata"]["initial_state"]}
    if selected == 0:
        exported = _load_state(students_dir / (name + ".pt"))["model"]
        result["compared_with"] = "17925 exported .pt (selected step 0 = initial weights)"
        result.update(_weight_difference(step0, exported))
    else:
        result["compared_with"] = "17925 initial_state digest only (the exported .pt holds trained weights)"
        if selected in common.SNAPSHOT_STEPS:
            exported = _load_state(students_dir / (name + ".pt"))["model"]
            mine_trained = _load_state(folder / f"snapshot_step{selected:04d}.pt")["model"]
            result["cross_platform_trained_weights_at_17925_selected_step"] = dict(
                _weight_difference(mine_trained, exported), step=selected,
                meaning="this run's step-k weights vs 17925's step-k weights; different platforms, informational")
    return result


def self_consistency(recipe, snapshots_dir, name, mine, tensors, device):
    rows = []
    label, architecture = mine["label"], mine["architecture"]
    for row in mine["validation"]:
        if not row.get("snapshot_saved"):
            continue
        path = snapshots_dir / "arms" / name / row["snapshot_file"]
        checkpoint = _load_state(path)
        model = recipe.TerminalScorer(architecture)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(device=device, dtype=torch.float32)
        ce = recipe._validation(model, tensors["inputs"]["validation"], tensors["targets"]["validation"][label])
        record = recipe._state_record(checkpoint["model"])
        rows.append({"step": row["step"], "logged_ce": row["own_validation_label_cross_entropy"],
                     "revalidated_ce": ce, "ce_bitwise_equal": ce == row["own_validation_label_cross_entropy"],
                     "file_sha256_matches": common.sha256_file(path) == row["snapshot_sha256"],
                     "state_digest_matches": record["sha256"] == row["state_sha256"] == checkpoint["metadata"]["state"]["sha256"],
                     "metadata_step_matches": checkpoint["metadata"]["step"] == row["step"]})
    passed = all(r["ce_bitwise_equal"] and r["file_sha256_matches"] and r["state_digest_matches"]
                 and r["metadata_step_matches"] for r in rows)
    return {"snapshots": len(rows), "passed": passed, "rows": rows}


def compare_with_reference(snapshots_dir, reference_dir, name, mine):
    reference = common.read_json(reference_dir / (name + "_history.json"))
    my_ce, ref_ce = _ce_by_step(mine), _ce_by_step(reference)
    ce_equal = {str(step): my_ce[step] == ref_ce[step] for step in STEPS}
    my_train = [(row["step"], row["soft_cross_entropy"], row["gradient_norm_before_clip"]) for row in mine["training"]]
    ref_train = [(row["step"], row["soft_cross_entropy"], row["gradient_norm_before_clip"]) for row in reference["training"]]
    equal_rows = sum(a == b for a, b in zip(my_train, ref_train))
    selected = reference["metadata"]["selected_step"]
    result = {
        "validation_ce_bitwise_equal_steps": sum(ce_equal.values()), "validation_steps_compared": len(STEPS),
        "max_abs_ce_diff": max(abs(my_ce[step] - ref_ce[step]) for step in STEPS),
        "training_rows_bitwise_equal": equal_rows, "training_rows_compared": len(ref_train),
        "training_row_counts_equal": len(my_train) == len(ref_train),
        "initial_state_equal": mine["initial_state"] == reference["metadata"]["initial_state"],
        "reference_selected_step": selected,
    }
    if selected in common.SNAPSHOT_STEPS:
        checkpoint = _load_state(snapshots_dir / "arms" / name / f"snapshot_step{selected:04d}.pt")
        result["selected_state_equal_snapshot"] = checkpoint["metadata"]["state"] == reference["metadata"]["selected_state"]
    else:
        result["selected_state_equal_snapshot"] = None  # selected step is not a snapshot step
    result["passed"] = (result["validation_ce_bitwise_equal_steps"] == len(STEPS)
                        and result["training_row_counts_equal"] and equal_rows == len(ref_train)
                        and result["initial_state_equal"] and result["selected_state_equal_snapshot"] is not False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshots", type=Path, required=True, help="output directory of snapshots.py")
    parser.add_argument("--labels-dir", type=Path, required=True, help="17925 gpu/labels")
    parser.add_argument("--students-dir", type=Path, required=True, help="17925 gpu/students, read only")
    parser.add_argument("--reference-fit", type=Path, default=None, help="optional reference_fit.py output")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None,
                        help="device for re-validation; default: the device of the snapshot run")
    parser.add_argument("--out", type=Path, required=True, help="new JSON report path")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("--out must be a new file: " + str(args.out))
    began = time.perf_counter()
    snapshots_dir, students_dir = args.snapshots.resolve(), args.students_dir.resolve()
    config = common.read_json(snapshots_dir / "run_config.json")
    summary = common.read_json(snapshots_dir / "run_summary.json")
    if summary.get("status") != "completed":
        raise ValueError("Snapshot run did not complete")
    recipe = common.load_recipe()
    device_name = args.device or ("cuda" if config["environment"]["device"].startswith("cuda") else "cpu")
    device, interop = common.configure_torch(device_name)
    arms = [row["arm"] for row in summary["arms"]]
    mine = {name: common.read_json(snapshots_dir / "arms" / name / "history.json") for name in arms}
    theirs = {name: common.read_json(students_dir / (name + "_history.json")) for name in arms}

    data = common.load_fit_arguments(args.labels_dir, students_dir)
    prepared = common.prepare(recipe, data)
    normalization_equal = common._arrays_equal(prepared["normalization"],
                                               common.load_npz(snapshots_dir / "normalization.npz"))
    tensors = common.to_tensors(recipe, prepared, device)

    vs17925 = {name: compare_with_17925(recipe, mine[name], theirs[name]) for name in arms}
    weights = {name: compare_weights(recipe, snapshots_dir, students_dir, name, mine[name], theirs[name])
               for name in arms}
    consistency = {name: self_consistency(recipe, snapshots_dir, name, mine[name], tensors, device) for name in arms}
    reference = None
    if args.reference_fit is not None:
        reference_dir = args.reference_fit.resolve()
        if common.read_json(reference_dir / "summary.json").get("status") != "completed":
            raise ValueError("Reference fit did not complete")
        reference = {name: compare_with_reference(snapshots_dir, reference_dir, name, mine[name]) for name in arms}

    step0_exported = [w for w in weights.values() if w["selected_step_17925"] == 0]
    flips = {name: {"rerun_ce_original_rule": row["original_rule_selected_step_on_rerun_ce"],
                    "job17925": row["selected_step_17925"]} for name, row in vs17925.items() if row["selection_flip"]}
    hard = {
        "normalization_npz_equals_recomputed": normalization_equal,
        "step0_snapshot_bitwise_equal_to_17925_exported_pt": all(w.get("bitwise_equal") for w in step0_exported),
        "step0_snapshot_digest_equals_17925_initial_state": all(
            w["step0_state_digest_equals_17925_initial_state"] for w in weights.values()),
        "self_consistency_all_snapshots": all(row["passed"] for row in consistency.values()),
    }
    if reference is not None:
        hard["reference_fit_bitwise_all_arms"] = all(row["passed"] for row in reference.values())
    report = {
        "purpose": "reproduction checks for a snapshots.py run (post-hoc plan 4.1)",
        "run_kind": config["run_kind"], "snapshot_run": str(snapshots_dir), "students_dir_17925": str(students_dir),
        "reference_fit": None if args.reference_fit is None else str(args.reference_fit.resolve()),
        "revalidation_environment": common.environment_record(device, interop),
        "hard_checks": hard, "hard_checks_passed": all(hard.values()),
        "summary": {
            "arms": len(arms),
            "i_vs_17925_validation_ce": {
                "comparison": "this run minus 17925 at steps 0,100,...,1000 (17925 = cuda:0, torch 2.5.1+cu121)",
                "max_abs_diff_all_arms_all_steps": max(r["max_abs_diff_all_steps"] for r in vs17925.values()),
                "max_abs_diff_trained_steps": max(r["max_abs_diff_trained_steps"] for r in vs17925.values()),
                "max_rel_diff_trained_steps": max(r["max_rel_diff_trained_steps"] for r in vs17925.values()),
                "max_abs_diff_step0": max(r["step0_abs_diff"] for r in vs17925.values()),
                "step0_bitwise_equal_arms": sum(r["step0_bitwise_equal"] for r in vs17925.values()),
                "per_arm_max_abs_diff": {name: r["max_abs_diff_all_steps"] for name, r in vs17925.items()},
                "selection_flips_under_original_rule": flips,
                "first_differing_logged_training_update": {
                    name: r["first_update_whose_logged_training_loss_differs"] for name, r in vs17925.items()},
            },
            "ii_step0_weights_vs_17925_exported_pt": {
                "arms_with_17925_selected_step0": len(step0_exported),
                "max_abs_param_diff": _max_or_none(w["max_abs_diff"] for w in step0_exported),
                "bitwise_equal_arms": sum(bool(w.get("bitwise_equal")) for w in step0_exported),
                "other_arms_step0_digest_equals_17925_initial_state": {
                    name: w["step0_state_digest_equals_17925_initial_state"]
                    for name, w in weights.items() if w["selected_step_17925"] != 0},
                "cross_platform_trained_weight_max_abs_diff": {
                    name: w["cross_platform_trained_weights_at_17925_selected_step"]["max_abs_diff"]
                    for name, w in weights.items() if "cross_platform_trained_weights_at_17925_selected_step" in w},
            },
            "iii_self_consistency": {
                "snapshots_revalidated": sum(row["snapshots"] for row in consistency.values()),
                "ce_bitwise_equal": sum(r["ce_bitwise_equal"] for row in consistency.values() for r in row["rows"]),
            },
            "iv_reference_fit": None if reference is None else {
                "arms": len(reference), "arms_passed": sum(row["passed"] for row in reference.values()),
                "validation_ce_bitwise_equal": sum(row["validation_ce_bitwise_equal_steps"] for row in reference.values()),
                "validation_ce_compared": sum(row["validation_steps_compared"] for row in reference.values()),
                "training_rows_bitwise_equal": sum(row["training_rows_bitwise_equal"] for row in reference.values()),
                "training_rows_compared": sum(row["training_rows_compared"] for row in reference.values()),
                "selected_state_checks": {name: row["selected_state_equal_snapshot"] for name, row in reference.items()},
            },
        },
        "i_vs_17925": vs17925, "ii_weights": weights, "iii_self_consistency": consistency,
        "iv_reference_fit": reference, "elapsed_seconds": time.perf_counter() - began,
        "hidden_parent_types_opened": False, "test_or_confirmation_data_opened": False,
    }
    common.write_json_new(args.out, report)
    print(json.dumps({"note": NOTE, "hard_checks": hard, "summary": report["summary"]}, ensure_ascii=False, indent=1),
          flush=True)
    return 0 if report["hard_checks_passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
