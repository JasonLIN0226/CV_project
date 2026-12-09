"""事后探索性分析，未预登记。

Offline deletion metrics on the 3072 job-17925 validation parents, for every
snapshot of one snapshots.py run, with two sanity references ("delete oldest"
and the teacher argmin of each label) and, in a separate block, the exported
17925 checkpoints.  Analysis only; nothing here feeds back into training or
any choice of snapshot.

Definitions and the evidence they follow
----------------------------------------
Frame types.  O occluded, S visible before t_c, P visible with t_c <= t < end,
E visible at end; P and E are the "new segment" (posthoc_label_diagnosis.py:
31-32, 45-56; docs/MOTION_V2_CONCLUSION_ZH.md:19).  They are read from
results/motion_v2/posthoc_20261109/parent_types.json, joined to the
validation parents by parent_id == states.json record id; pool, clock,
episode_id and pair_id must agree for all 3072 rows.  Time rank 0/1/2 =
oldest/middle/newest timestamp within the pool (candidate_keys,
posthoc_label_diagnosis.py:63-68).

Student deletion.  The candidate with the largest deletion logit; on an exact
tie the smaller frame index.  This is the online selector: scores = -logits
(step34_core.py:466-472), observable_update keeps sorted(pool, key=(score, t),
reverse=True)[:2] (step34_core.py:140-143).  Logits are computed in eval /
inference mode on the train-normalized validation inputs in batches of 512,
exactly as step34_students._validation (:254-261); the CE recomputed from these
logits is compared with the CE logged for the snapshot.  (Online the scorer
sees one parent at a time; batched and single-row logits can differ in the
last bits, which matters only for near-ties.)

Teacher argmin of a label.  numpy.argmin over the raw label row, first slot on
ties, as two_new_alignment (posthoc_label_diagnosis.py:131); shuffle labels
use the per-parent permutation of step34_students.stable_parent_permutations
(:213-231).  For future_attention the argmin deletes the least-attended
candidate, matching the negative-sign training target
(docs/MOTION_V2_CONCLUSION_ZH.md:21).  Tie-averaged rates are reported too.
Pools are stored in ascending time, so first slot = smaller frame index.

"delete oldest".  Deletes the earliest timestamp of the pool (FIFO,
step34_core.py:118-119).

(a) Two-new-segment parents: exactly two P/E and one O/S
    (posthoc_label_diagnosis.py:120-124; 338 validation parents,
    docs/MOTION_V2_CONCLUSION_ZH.md:67).  Correct = the O/S frame is deleted,
    i.e. the two new-segment frames are kept (both kept frames would be
    "sufficient", the online success notion, step34_core.py:536-537).  Random
    reference 1/3.  Also stratified by the time rank of the frame that should
    be deleted.
(b) Informative parents: one or two P/E and at least one O/S
    (posthoc_label_diagnosis.py:150, 157; 1030 validation parents,
    docs/MOTION_V2_CONCLUSION_ZH.md:27-30).  Protection rate (parent level) =
    fraction of informative parents whose deletion removes an O/S frame, so no
    new-segment frame is lost; random 2/3 (one new) and 1/3 (two new).  No
    written definition of "protection rate" exists in the repository (searched
    docs/, experiments/, results/), so this operationalisation is ours; the
    frame-level variant (mean fraction of the parent's P/E frames that
    survive, random 2/3) is reported beside it.

Hidden types are loaded only after every deletion has been computed and are
used only as masks for these metrics; parent_types.json must carry
analysis_only_never_model_input = true.  Rows keep the exported multiplicity
(siblings, behaviors and clocks share episodes), so they are not independent
samples and no significance is claimed.

Snapshots of a CPU run are that run's own weights for step > 0 (review
finding F2); the exported-17925 block is kept separate and never mixed in.
No confirmation/test data are opened.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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
np, torch, NOTE = common.np, common.torch, common.NOTE
NEW_TYPES = ("P", "E")
DEFAULT_PARENT_TYPES = common.REPO / "results/motion_v2/posthoc_20261109/parent_types.json"
PARENT_TYPES_SHA256 = "5e1152be6c43dec537e35df269b7214f116bdc0b1452b3a19711c7354a6a0144"  # posthoc_20261109/SHA256SUMS
TABLE_STEPS = (0, 25, 50, 75, 100, 125, 150, 200, 300, 500, 1000)


# ----------------------------------------------------------------------------- deletions (no hidden types)

def forward_logits(recipe, architecture, state, inputs, device):
    model = recipe.TerminalScorer(architecture)
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    chunks = []
    rows = len(inputs["items"])
    with torch.inference_mode():
        for at in range(0, rows, recipe.VALIDATION_BATCH_SIZE):                    # step34_students.py:258-260
            end = min(at + recipe.VALIDATION_BATCH_SIZE, rows)
            chunks.append(model(inputs["items"][at:end], inputs["context"][at:end]))
    return chunks


def ce_from_chunks(recipe, chunks, targets):
    """Same reduction as step34_students._validation (:256-262)."""
    total, at = 0., 0
    with torch.inference_mode():
        for logits in chunks:
            end = at + len(logits)
            total += float(recipe.soft_cross_entropy(logits, targets[at:end]).double().sum().item())
            at = end
    return total / at


def student_deletions(logits, pools):
    """Largest logit deleted; exact ties -> smaller frame index (step34_core.py:143, 472)."""
    top = logits == logits.max(axis=1, keepdims=True)
    times = np.where(top, pools, np.iinfo(np.int64).max)
    return times.argmin(axis=1), top.sum(axis=1) > 1


def teacher_deletions(recipe, raw, permutations):
    result = {}
    for label in recipe.LABELS:
        source = recipe.SHUFFLE_SOURCES.get(label, label)
        costs = np.asarray(raw[source], dtype=np.float64)
        if label != source:
            costs = np.take_along_axis(costs, permutations, axis=1)               # step34_students.py:230-231
        result[label] = (costs.argmin(axis=1), costs == costs.min(axis=1, keepdims=True))
    return result


# ----------------------------------------------------------------------------- hidden-type masks (analysis only)

def type_masks(parent_types_path, records, pools):
    payload = common.read_json(parent_types_path)
    if payload.get("analysis_only_never_model_input") is not True:
        raise ValueError("parent_types.json must be marked analysis_only_never_model_input")
    by_id = {row["parent_id"]: row for row in payload["records"] if row["split"] == "validation"}
    if len(by_id) != len(records):
        raise ValueError("Validation parent-type rows differ from the validation parents")
    types = []
    for record in records:
        row = by_id[record["id"]]
        if (row["pool"], row["clock"], row["episode_id"], row["pair_id"]) != (
                record["pool"], record["clock"], record["episode_id"], record["pair_id"]):
            raise ValueError("Parent-type row disagrees with states.json: " + record["id"])
        types.append(row["types"])
    new = np.asarray([[kind in NEW_TYPES for kind in row] for row in types])
    nnew = new.sum(axis=1)
    ranks = np.argsort(np.argsort(pools, axis=1, kind="stable"), axis=1, kind="stable")
    nonnew_slot = np.argmax(~new, axis=1)
    return {"new": new, "nnew": nnew, "two_new": nnew == 2, "informative": (nnew >= 1) & (nnew <= 2),
            "nonnew_slot": nonnew_slot, "nonnew_rank": ranks[np.arange(len(pools)), nonnew_slot],
            "composition": types}


def _rate(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else None


def deletion_metrics(deleted, masks, minima=None, ties=None):
    rows = np.arange(len(deleted))
    deleted_is_new = masks["new"][rows, deleted]
    two, informative = masks["two_new"], masks["informative"]
    correct = deleted == masks["nonnew_slot"]
    a = {"parents": int(two.sum()), "correct": int(correct[two].sum()),
         "keep_correct_pair_rate": _rate(correct[two].sum(), two.sum()), "by_time_rank_of_frame_to_delete": {}}
    for rank in (0, 1, 2):
        mask = two & (masks["nonnew_rank"] == rank)
        a["by_time_rank_of_frame_to_delete"][str(rank)] = {
            "parents": int(mask.sum()), "correct": int(correct[mask].sum()), "rate": _rate(correct[mask].sum(), mask.sum())}
    protected = ~deleted_is_new
    kept_fraction = (masks["nnew"] - deleted_is_new) / np.maximum(masks["nnew"], 1)
    b = {"parents": int(informative.sum()), "protected": int(protected[informative].sum()),
         "protection_rate": _rate(protected[informative].sum(), informative.sum()),
         "frame_level_new_frame_retention_rate": float(kept_fraction[informative].mean()), "by_new_frame_count": {}}
    for count in (1, 2):
        mask = informative & (masks["nnew"] == count)
        b["by_new_frame_count"][str(count)] = {
            "parents": int(mask.sum()), "protected": int(protected[mask].sum()),
            "protection_rate": _rate(protected[mask].sum(), mask.sum()),
            "frame_level_new_frame_retention_rate": float(kept_fraction[mask].mean())}
    result = {"a_two_new_segment": a, "b_informative": b}
    if ties is not None:
        result["exact_logit_ties"] = {"all": int(ties.sum()), "two_new": int(ties[two].sum()),
                                      "informative": int(ties[informative].sum())}
    if minima is not None:
        count = minima.sum(axis=1)
        result["teacher_ties"] = {
            "two_new_exact_tie_parents": int((count[two] > 1).sum()),
            "informative_exact_tie_parents": int((count[informative] > 1).sum()),
            "two_new_tie_averaged_keep_correct_pair_rate":
                float((minima[rows, masks["nonnew_slot"]] / count)[two].mean()),
            "informative_tie_averaged_protection_rate": float(((minima & ~masks["new"]).sum(axis=1) / count)[informative].mean()),
        }
    return result


def random_reference(masks):
    two, informative, nnew = masks["two_new"], masks["informative"], masks["nnew"]
    one = informative & (nnew == 1)
    return {"a_keep_correct_pair_rate": 1. / 3., "a_each_rank": 1. / 3.,
            "b_protection_rate": float((one.sum() * 2. / 3. + (informative & two).sum() / 3.) / informative.sum()),
            "b_protection_rate_one_new": 2. / 3., "b_protection_rate_two_new": 1. / 3.,
            "b_frame_level_new_frame_retention_rate": 2. / 3.,
            "meaning": "uniformly random deletion among the three candidates"}


def _pick(metrics):
    a, b = metrics["a_two_new_segment"], metrics["b_informative"]
    return {"a": a["keep_correct_pair_rate"],
            "a_rank0": a["by_time_rank_of_frame_to_delete"]["0"]["rate"],
            "a_rank1": a["by_time_rank_of_frame_to_delete"]["1"]["rate"],
            "a_rank2": a["by_time_rank_of_frame_to_delete"]["2"]["rate"],
            "b_protection": b["protection_rate"], "b_frame_level": b["frame_level_new_frame_retention_rate"]}


# ----------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshots", type=Path, required=True, help="output directory of snapshots.py")
    parser.add_argument("--labels-dir", type=Path, required=True, help="17925 gpu/labels")
    parser.add_argument("--students-dir", type=Path, required=True, help="17925 gpu/students, read only")
    parser.add_argument("--parent-types", type=Path, default=DEFAULT_PARENT_TYPES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None,
                        help="forward device; default: the device of the snapshot run")
    parser.add_argument("--skip-exported-17925", action="store_true",
                        help="do not evaluate the exported 17925 checkpoints (separate reference block)")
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

    # 1. Inputs exactly as in the run (no hidden types).
    data = common.load_fit_arguments(args.labels_dir, students_dir)
    prepared = common.prepare(recipe, data)
    if not common._arrays_equal(prepared["normalization"], common.load_npz(snapshots_dir / "normalization.npz")):
        raise ValueError("Snapshot-run normalization differs from the recomputed train normalization")
    tensors = common.to_tensors(recipe, prepared, device)
    inputs, targets = tensors["inputs"]["validation"], tensors["targets"]["validation"]
    records = data["validation"]["records"]
    pools = np.asarray([record["pool"] for record in records], dtype=np.int64)
    if pools.shape != (recipe.VALIDATION_ROWS, 3) or any(len(set(row)) != 3 for row in pools.tolist()):
        raise ValueError("Every validation parent needs three distinct candidate timestamps")
    pools_ascending = bool(np.all(np.diff(pools, axis=1) > 0))

    # 2. Every deletion, before hidden types are read.
    arms = [row["arm"] for row in summary["arms"]]
    predictions, ce_checks = {}, {}
    for name in arms:
        history = common.read_json(snapshots_dir / "arms" / name / "history.json")
        predictions[name], ce_checks[name] = {}, {}
        for row in history["validation"]:
            if not row.get("snapshot_saved"):
                continue
            path = snapshots_dir / "arms" / name / row["snapshot_file"]
            if common.sha256_file(path) != row["snapshot_sha256"]:
                raise ValueError("Snapshot file changed: " + str(path))
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
            chunks = forward_logits(recipe, history["architecture"], checkpoint["model"], inputs, device)
            ce = ce_from_chunks(recipe, chunks, targets[history["label"]])
            logits = torch.cat(chunks).cpu().numpy()
            predictions[name][row["step"]] = student_deletions(logits, pools)
            ce_checks[name][str(row["step"])] = {"logged": row["own_validation_label_cross_entropy"], "recomputed": ce,
                                                 "bitwise_equal": ce == row["own_validation_label_cross_entropy"]}
    exported = {}
    if not args.skip_exported_17925:
        for name in arms:
            metadata = common.read_json(students_dir / (name + "_history.json"))["metadata"]
            checkpoint = torch.load(str(students_dir / (name + ".pt")), map_location="cpu", weights_only=True)
            chunks = forward_logits(recipe, metadata["architecture"], checkpoint["model"], inputs, device)
            exported[name] = (metadata["selected_step"], metadata["selected_validation_label_cross_entropy"],
                              ce_from_chunks(recipe, chunks, targets[metadata["label"]]),
                              student_deletions(torch.cat(chunks).cpu().numpy(), pools))
    oldest = pools.argmin(axis=1)
    teacher = teacher_deletions(recipe, prepared["raw_validation"], prepared["supervision"]["validation_permutations"])

    # 3. Hidden types: analysis-only masks.
    parent_types_sha = common.sha256_file(args.parent_types)
    if parent_types_sha != PARENT_TYPES_SHA256:
        raise ValueError("parent_types.json differs from results/motion_v2/posthoc_20261109/SHA256SUMS")
    masks = type_masks(args.parent_types, records, pools)

    students = {}
    for name in arms:
        architecture, label, seed = common.parse_arm(recipe, name)
        students[name] = {"architecture": architecture, "label": label, "seed": seed, "steps": {
            str(step): deletion_metrics(deleted, masks, ties=ties) for step, (deleted, ties) in sorted(predictions[name].items())}}
    means, table = {}, []
    groups = {}
    for name, row in students.items():
        groups.setdefault((row["architecture"], row["label"]), []).append(row)
    for (architecture, label), rows in groups.items():
        steps = sorted({int(step) for row in rows for step in row["steps"]})
        means.setdefault(architecture, {})[label] = {}
        for step in steps:
            picked = [_pick(row["steps"][str(step)]) for row in sorted(rows, key=lambda r: r["seed"])]
            entry = {key: float(np.mean([p[key] for p in picked])) for key in picked[0]}
            entry["seeds"] = [row["seed"] for row in sorted(rows, key=lambda r: r["seed"])]
            entry["per_seed"] = {key: [p[key] for p in picked] for key in picked[0]}
            means[architecture][label][str(step)] = entry
            table.append(dict(architecture=architecture, label=label, step=step,
                              **{key: entry[key] for key in picked[0]}))
    references = {
        "delete_oldest": deletion_metrics(oldest, masks),
        "teacher_argmin": {label: deletion_metrics(deleted, masks, minima=minima)
                           for label, (deleted, minima) in teacher.items()},
    }
    exported_block = None
    if exported:
        exported_block = {name: {"selected_step_17925": step, "selected_ce_17925": logged_ce,
                                 "ce_recomputed_here": ce, "metrics": deletion_metrics(deleted, masks, ties=ties),
                                 "meaning": "17925 exported checkpoint (cuda:0-trained unless step 0); not a snapshot of this run"}
                          for name, (step, logged_ce, ce, (deleted, ties)) in exported.items()}
    counts = {
        "validation_parents": int(len(records)),
        "new_frame_count_distribution": {str(k): int((masks["nnew"] == k).sum()) for k in range(4)},
        "two_new_segment_parents": int(masks["two_new"].sum()),
        "two_new_by_time_rank_of_frame_to_delete": {
            str(r): int((masks["two_new"] & (masks["nonnew_rank"] == r)).sum()) for r in (0, 1, 2)},
        "informative_parents": int(masks["informative"].sum()),
        "informative_by_new_frame_count": {str(k): int((masks["informative"] & (masks["nnew"] == k)).sum()) for k in (1, 2)},
        "pools_stored_in_ascending_time": pools_ascending,
    }
    report = {
        "purpose": "offline deletion metrics per snapshot (post-hoc plan 4.1); analysis only",
        "run_kind": config["run_kind"], "snapshot_run": str(snapshots_dir),
        "definitions": {
            "frame_types": "O occluded, S visible before t_c, P visible t_c<=t<end, E visible at end; P/E new segment",
            "student_deletion": "argmax deletion logit, exact ties -> smaller frame index (step34_core.py:143, 466-472)",
            "teacher_argmin": "numpy.argmin of the raw label row, first slot on ties (posthoc_label_diagnosis.py:131); "
                              "shuffle labels permuted as in step34_students.py:230-231",
            "delete_oldest": "delete the earliest timestamp in the pool (FIFO, step34_core.py:118-119)",
            "a": "two-new-segment parents (exactly two P/E + one O/S); correct = the O/S frame is deleted; stratified "
                 "by the time rank (0 oldest, 1 middle, 2 newest) of that frame",
            "b_protection_rate": "informative parents (1-2 P/E and >=1 O/S); protected = the deleted frame is O/S, so "
                                 "no P/E frame is lost (our operationalisation; no prior written definition found)",
            "b_frame_level": "mean over informative parents of the fraction of P/E frames that survive the deletion",
            "hidden_types": "parent_types.json read only after all deletions were computed; masks only",
            "weights": "snapshots of this run (step > 0: this platform's own weights, review finding F2); exported "
                       "17925 checkpoints are reported in a separate block",
        },
        "inputs": {"parent_types": str(args.parent_types.resolve()), "parent_types_sha256": parent_types_sha,
                   "labels_dir": str(args.labels_dir.resolve()), "students_dir": str(students_dir),
                   "snapshot_run_config_sha256": common.sha256_file(snapshots_dir / "run_config.json")},
        "parent_counts": counts, "random_reference": random_reference(masks), "references": references,
        "students_mean_over_seeds": means, "students_table": table, "students_per_arm": students,
        "ce_recomputed_from_metric_logits": {
            "all_bitwise_equal_to_logged": all(v["bitwise_equal"] for rows in ce_checks.values() for v in rows.values()),
            "per_arm": ce_checks},
        "exported_17925_checkpoints": exported_block,
        "environment": common.environment_record(device, interop), "elapsed_seconds": time.perf_counter() - began,
        "hidden_types_use": "analysis-only stratification after deletions were computed; never a model input, "
                            "snapshot choice or selection decision",
        "test_or_confirmation_data_opened": False,
    }
    common.write_json_new(args.out, report)
    print("arch  label                   step  a_keep  rank0  rank1  rank2  b_prot  b_frame", flush=True)
    for row in table:
        if row["step"] in TABLE_STEPS:
            print(f"{row['architecture']:<5} {row['label']:<23} {row['step']:>4}  {row['a']:.3f}  {row['a_rank0']:.3f}  "
                  f"{row['a_rank1']:.3f}  {row['a_rank2']:.3f}  {row['b_protection']:.3f}   {row['b_frame_level']:.3f}")
    for name, value in [("delete_oldest", references["delete_oldest"])] + [
            ("teacher_" + label, value) for label, value in references["teacher_argmin"].items()]:
        p = _pick(value)
        print(f"{name:<36} {p['a']:.3f}  {p['a_rank0']:.3f}  {p['a_rank1']:.3f}  {p['a_rank2']:.3f}  "
              f"{p['b_protection']:.3f}   {p['b_frame_level']:.3f}")
    print(json.dumps({"note": NOTE, "parent_counts": counts,
                      "ce_recomputed_all_bitwise_equal": report["ce_recomputed_from_metric_logits"]["all_bitwise_equal_to_logged"]},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
