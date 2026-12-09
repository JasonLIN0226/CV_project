"""事后探索性分析，未预登记。

Post-hoc plan section 4.1, CPU part: a re-run of the job-17925 deletion-cost
student recipe that saves early weight snapshots.  Job 17925 kept only one
checkpoint per arm (the minimum own-label validation CE over steps
0,100,...,1000), and all 48 local/use-time/shuffle arms selected step 0, so no
trained weights of those arms exist.  This script retrains chosen arms with
the unchanged recipe and keeps every snapshot; it selects nothing.

What "unchanged recipe" means here
----------------------------------
* experiments/motion_v2/step34_students.py is imported from its file and never
  edited.  Its sha256 must equal the ``source_sha256`` recorded by 17925
  (students/provenance.json), otherwise the run stops.
* The fit_students arguments are rebuilt exactly as
  run_step34_recovery1.py:241-248 built them: ``inputs.npz`` (items, context)
  and ``labels.npz`` (five raw labels) are the arrays that core.behavior_states
  and core.deletion_labels returned and saved (step34_core.py:371-372, 404-406),
  and the parent IDs are ``[r['id'] for r in states.json['records']]``
  (step34_core.py:361-374).  The ID order must equal 17925's source_ids.json.
* Reused unchanged: validate_inputs, validate_labels, _validate_ids,
  fit_normalization, normalize_inputs, training_label_scales, soft_targets
  (with stable_parent_permutations), minibatch_indices, initialized_student
  (TerminalScorer), soft_cross_entropy, _validation, _state_record,
  _synchronize, _write_npz and the module constants.  Before any training the
  recomputed normalization, label scales, supervision audit (raw labels, nine
  soft targets, train/validation shuffle permutations) and minibatch indices
  must be bitwise equal to the 17925 exports, and every arm's initial weights
  must have the 17925 ``initial_state`` digest; otherwise the run stops.
* Deterministic settings of 17925: torch.set_num_threads(4) and
  use_deterministic_algorithms(True) (step34_students.py:321-322),
  set_num_interop_threads(4) and TF32 off (run_step34_recovery1.py:203-205),
  CUBLAS_WORKSPACE_CONFIG=:4096:8 on CUDA (run_step34_recovery1.sbatch:20).
* fit_students has no hook for intermediate weights, so its per-arm inner loop
  (step34_students.py:378-413) is copied in ``train_arm`` with line citations.
  The only changes: (a) snapshots, (b) no checkpoint selection (the copied loop
  drops :385 best tracking and :392-394), (c) own-label validation CE at every
  step in VALIDATION_STEPS.  None of them touches parameters, optimizer state,
  RNG streams or the minibatch order; the scorer has no dropout/batch norm, so
  the extra eval()/train() toggles are numerically inert.

Snapshot k = the weights at the top of loop iteration k, i.e. after k optimizer
updates and before update k+1 -- exactly the point where the original loop runs
validation when k % 100 == 0 (step34_students.py:389-391).  Snapshots are saved
at SNAPSHOT_STEPS = 0,25,...,300,500,1000; validation CE is recorded at
VALIDATION_STEPS = SNAPSHOT_STEPS plus 0,100,...,1000.

Platform caveat (review finding F2).  17925 trained on cuda:0 with torch
2.5.1+cu121.  A CPU run reproduces the 17925 inputs and initial weights bit for
bit, but floating-point results of the updates differ after the first few
updates.  So for k > 0 a CPU snapshot k is this CPU run's own step-k weights,
NOT the weights 17925 validated at step k.  Outputs are therefore labelled
``cpu_rerun_of_17925_recipe``; only step 0 may be identified with 17925
weights.  check_reproduction.py reports the CE differences per arm and step.

Usage (Burst: ``python -I -B``; local Mac: ``python3 -E -B`` because torch is
in the user site-packages there)::

    python -I -B experiments/motion_v2/posthoc_20261208/snapshots.py \
        --labels-dir .../gpu/labels --students-dir .../gpu/students \
        --out NEW_DIR [--device cpu|cuda] [--arms a,b,...] [--include-independent] \
        [--inventory .../gpu/artifact_sha256.json]

Hidden parent types (results/motion_v2/posthoc_20261109/parent_types.json) are
never opened here.  No confirmation/test data are opened or generated.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch

NOTE = "事后探索性分析，未预登记"
HERE = Path(__file__).resolve().parent
MOTION_DIR = HERE.parent
REPO = HERE.parents[2]
STUDENTS_SOURCE = MOTION_DIR / "step34_students.py"
SNAPSHOT_STEPS = tuple(range(0, 301, 25)) + (500, 1000)
ORIGINAL_VALIDATION_STEPS = tuple(range(0, 1001, 100))
VALIDATION_STEPS = tuple(sorted(set(SNAPSHOT_STEPS) | set(ORIGINAL_VALIDATION_STEPS)))
DEFAULT_ARCHITECTURE = "set"
DEFAULT_LABELS = ("local_position", "use_time_position", "local_feature", "use_time_feature",
                  "shuffle_local_position", "future_attention")
SPLITS = ("train", "validation")
LABEL_FILES = ("inputs.npz", "labels.npz", "states.json")
STUDENT_SHARED_FILES = ("source_ids.json", "normalization.npz", "label_scales.json", "supervision_audit.npz",
                        "minibatch_indices.npz", "provenance.json", "summary.json")
SNAPSHOT_DEFINITION = ("snapshot k = weights at the top of iteration k of the copied fit_students loop, i.e. after "
                       "k optimizer updates and before update k+1; for k % 100 == 0 this is exactly where the "
                       "original loop validates (step34_students.py:389-391)")


# ----------------------------------------------------------------------------- small helpers

def load_recipe():
    """Import the frozen step34_students.py from its file (never edited)."""
    key = "_posthoc_20261208_step34_students"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, str(STUDENTS_SOURCE))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    module = sys.modules[key]
    if (module.STEPS, module.VALIDATE_EVERY, module.SEEDS) != (1000, 100, (17, 29, 43)):
        raise ValueError("Frozen recipe constants differ from the 17925 recipe")
    return module


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json_new(path, value):
    """Write a new JSON file whose first key is the post-hoc note."""
    if not isinstance(value, dict):
        raise TypeError("JSON outputs must be objects")
    if value.get("note", NOTE) != NOTE:
        raise ValueError("Unexpected note value")
    ordered = {"note": NOTE}
    ordered.update((key, item) for key, item in value.items() if key != "note")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(ordered, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return path


def load_npz(path):
    with np.load(str(path), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def arm_name(architecture, label, seed):
    return f"{architecture}_{label}_seed{seed}"  # same naming as step34_students.py:416


def parse_arm(recipe, name):
    for architecture in recipe.ARCHITECTURES:
        prefix = architecture + "_"
        if name.startswith(prefix):
            label, separator, seed_text = name[len(prefix):].rpartition("_seed")
            if separator and label in recipe.LABELS and seed_text.isdigit() and int(seed_text) in recipe.SEEDS:
                return architecture, label, int(seed_text)
    raise ValueError("Unknown arm name (expected <architecture>_<label>_seed<seed>): " + repr(name))


def resolve_arms(recipe, arms_text=None, include_independent=False):
    if arms_text:
        names = [item.strip() for item in arms_text.split(",") if item.strip()]
    else:
        names = [arm_name(DEFAULT_ARCHITECTURE, label, seed) for label in DEFAULT_LABELS for seed in recipe.SEEDS]
    arms = {parse_arm(recipe, name) for name in names}
    if include_independent:
        arms |= {("independent", label, seed) for architecture, label, seed in arms if architecture == "set"}
    # Original fit order: architecture -> label -> seed (step34_students.py:374-376).
    return sorted(arms, key=lambda arm: (recipe.ARCHITECTURES.index(arm[0]), recipe.LABELS.index(arm[1]),
                                         recipe.SEEDS.index(arm[2])))


def configure_torch(device_name):
    """Deterministic settings of 17925; returns (device, interop note)."""
    cuda = device_name == "cuda"
    if cuda:
        # run_step34_recovery1.sbatch:20; must be set before the first cuBLAS call.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
    torch.set_num_threads(4)                       # step34_students.py:321, run_step34_recovery1.py:203
    try:
        torch.set_num_interop_threads(4)           # run_step34_recovery1.py:203
        interop = "set_num_interop_threads(4) applied"
    except RuntimeError as error:                  # only possible if inter-op work already started
        interop = "set_num_interop_threads(4) not applied: " + str(error)
    torch.backends.cuda.matmul.allow_tf32 = False  # run_step34_recovery1.py:204
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)       # step34_students.py:322, run_step34_recovery1.py:205
    return torch.device("cuda:0" if cuda else "cpu"), interop


def environment_record(device, interop_note):
    record = {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "machine": platform.machine(), "numpy": np.__version__, "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda, "device": str(device),
        "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
        "interop_threads_note": interop_note,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "environment_variables": {key: os.environ.get(key) for key in (
            "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "SLURMD_NODENAME", "TZ")},
        "torch_build_config": torch.__config__.show(),
        "dont_write_bytecode": sys.dont_write_bytecode,
    }
    if device.type == "cuda":
        record["cuda_device_name"] = torch.cuda.get_device_name(device)
    return record


# ----------------------------------------------------------------------------- inputs

def input_paths(labels_dir, students_dir):
    paths = [Path(labels_dir) / split / name for split in SPLITS for name in LABEL_FILES]
    paths += [Path(students_dir) / name for name in STUDENT_SHARED_FILES]
    return paths


def verify_inputs(labels_dir, students_dir, inventory=None, extra=()):
    """sha256 of every input file; optional check against the 17925 export inventory.

    The inventory (gpu/artifact_sha256.json) lists paths relative to the 17925
    ``gpu`` folder, i.e. the common parent of labels/ and students/.
    """
    labels_dir, students_dir = Path(labels_dir).resolve(), Path(students_dir).resolve()
    paths = input_paths(labels_dir, students_dir) + [Path(path).resolve() for path in extra]
    root = labels_dir.parent
    entries = read_json(inventory) if inventory is not None else None
    if entries is not None and students_dir.parent != root:
        raise ValueError("With --inventory, labels and students must share the 17925 gpu folder")
    rows = {}
    for path in paths:
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = str(path)
        digest = sha256_file(path)
        row = {"path": str(path), "sha256": digest}
        if entries is not None:
            row["inventory_sha256"] = entries.get(relative)
            row["matches_inventory"] = digest == entries.get(relative)
        rows[relative] = row
    result = {"files": rows, "inventory": None if inventory is None else str(Path(inventory).resolve())}
    if inventory is not None:
        result["inventory_sha256"] = sha256_file(inventory)
        result["all_match_inventory"] = all(row["matches_inventory"] for row in rows.values())
        if not result["all_match_inventory"]:
            bad = [key for key, row in rows.items() if not row["matches_inventory"]]
            raise ValueError("Input files differ from the 17925 export inventory: " + ", ".join(bad))
    return result


def load_fit_arguments(labels_dir, students_dir):
    """Rebuild fit_students' arguments as run_step34_recovery1.py:241-248 did."""
    labels_dir, students_dir = Path(labels_dir), Path(students_dir)
    data = {}
    for split in SPLITS:
        states = read_json(labels_dir / split / "states.json")
        if states.get("split") != split:
            raise ValueError("states.json split differs: " + split)
        data[split] = {"inputs": load_npz(labels_dir / split / "inputs.npz"),
                       "labels": load_npz(labels_dir / split / "labels.npz"),
                       "ids": [record["id"] for record in states["records"]],
                       "records": states["records"]}
    source_ids = read_json(students_dir / "source_ids.json")
    for split in SPLITS:
        if data[split]["ids"] != source_ids[split]:
            raise ValueError("states.json parent order differs from 17925 source_ids.json: " + split)
    return data


def prepare(recipe, data):
    """Same preparation as fit_students (step34_students.py:305-311, 324-341)."""
    S = recipe
    train = S.validate_inputs(data["train"]["inputs"], S.TRAIN_ROWS)
    validation = S.validate_inputs(data["validation"]["inputs"], S.VALIDATION_ROWS)
    raw_train = S.validate_labels(data["train"]["labels"], S.TRAIN_ROWS)
    raw_validation = S.validate_labels(data["validation"]["labels"], S.VALIDATION_ROWS)
    train_ids = S._validate_ids(data["train"]["ids"], S.TRAIN_ROWS)
    val_ids = S._validate_ids(data["validation"]["ids"], S.VALIDATION_ROWS)
    if set(train_ids) & set(val_ids):
        raise ValueError("Train and validation parent IDs overlap")
    normalization = S.fit_normalization(train)
    scales = S.training_label_scales(raw_train)
    train_targets, train_permutations = S.soft_targets(raw_train, train_ids, scales)
    val_targets, val_permutations = S.soft_targets(raw_validation, val_ids, scales)
    supervision = {"train_permutations": train_permutations, "validation_permutations": val_permutations}
    for split, labels, targets in (("train", raw_train, train_targets), ("validation", raw_validation, val_targets)):
        supervision.update({split + "_raw_" + name: value for name, value in labels.items()})
        supervision.update({split + "_target_" + name: value for name, value in targets.items()})
    batches = {seed: S.minibatch_indices(seed, S.TRAIN_ROWS) for seed in S.SEEDS}
    return {"train": train, "validation": validation, "raw_train": raw_train, "raw_validation": raw_validation,
            "train_ids": train_ids, "val_ids": val_ids, "normalization": normalization, "scales": scales,
            "train_targets": train_targets, "val_targets": val_targets, "supervision": supervision,
            "batches": batches}


def _arrays_equal(mine, theirs):
    if set(mine) != set(theirs):
        return False
    for key in theirs:
        a, b = np.asarray(mine[key]), np.asarray(theirs[key])
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            return False
    return True


def verify_against_17925(recipe, prepared, students_dir):
    """Bitwise comparison of the recomputed shared artifacts with the 17925 exports."""
    students_dir = Path(students_dir)
    provenance = read_json(students_dir / "provenance.json")
    batches = {"seed" + str(seed): value for seed, value in prepared["batches"].items()}
    checks = {
        "recipe_source_sha256": sha256_file(STUDENTS_SOURCE),
        "recipe_source_sha256_equals_17925": sha256_file(STUDENTS_SOURCE) == provenance["source_sha256"],
        "normalization_bitwise_equal": _arrays_equal(prepared["normalization"],
                                                     load_npz(students_dir / "normalization.npz")),
        "label_scales_exactly_equal": prepared["scales"] == read_json(students_dir / "label_scales.json")["scales"],
        "supervision_audit_bitwise_equal": _arrays_equal(prepared["supervision"],
                                                         load_npz(students_dir / "supervision_audit.npz")),
        "minibatch_indices_bitwise_equal": _arrays_equal(batches, load_npz(students_dir / "minibatch_indices.npz")),
        "raw_input_array_records_equal_17925_provenance": {
            split: {name: recipe._array_record(value) for name, value in prepared[split].items()}
            for split in SPLITS} == provenance["raw_input_arrays"],
        "raw_label_array_records_equal_17925_provenance": {
            split: {name: recipe._array_record(value) for name, value in prepared["raw_" + split].items()}
            for split in SPLITS} == provenance["raw_label_arrays"],
        "17925_device": provenance["device"], "17925_torch_version": provenance["torch_version"],
        "17925_numpy_version": provenance["numpy_version"],
    }
    required = ("recipe_source_sha256_equals_17925", "normalization_bitwise_equal", "label_scales_exactly_equal",
                "supervision_audit_bitwise_equal", "minibatch_indices_bitwise_equal",
                "raw_input_array_records_equal_17925_provenance", "raw_label_array_records_equal_17925_provenance")
    checks["all_equal"] = all(checks[key] is True for key in required)
    return checks


def to_tensors(recipe, prepared, device):
    """Same tensors as fit_students (step34_students.py:366-372)."""
    S = recipe
    inputs = {split: {name: torch.as_tensor(value, device=device, dtype=torch.float32)
                      for name, value in S.normalize_inputs(prepared[split], prepared["normalization"]).items()}
              for split in SPLITS}
    targets = {split: {name: torch.as_tensor(value, device=device, dtype=torch.float32)
                       for name, value in values.items()}
               for split, values in (("train", prepared["train_targets"]), ("validation", prepared["val_targets"]))}
    batches = {seed: torch.as_tensor(value, device=device, dtype=torch.long)
               for seed, value in prepared["batches"].items()}
    return {"inputs": inputs, "targets": targets, "batches": batches}


# ----------------------------------------------------------------------------- the copied loop

def train_arm(recipe, architecture, label, seed, tensors, device):
    """One arm of fit_students, copied from step34_students.py:378-413.

    Copied because fit_students (step34_students.py:296-447) runs all 54 arms
    inside one function with no hook that exposes the model between updates.
    Every line below that is not marked ADDED is the original statement at the
    cited line; ADDED lines only read the model.
    """
    S = recipe
    model = S.initialized_student(architecture, seed, device)                      # :378
    initial = S._state_record(model.state_dict())                                  # :379
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)                      # :384
    validation, training, snapshots = [], [], {}                                   # :386 (no best tracking, :385)
    snapshot_steps, validation_steps = set(SNAPSHOT_STEPS), set(VALIDATION_STEPS)  # ADDED
    S._synchronize(device)                                                         # :387
    started = time.perf_counter()                                                  # :388
    for step in range(S.STEPS + 1):                                                # :389
        if step in validation_steps:                                               # :390, ADDED superset of step % 100 == 0
            ce = S._validation(model, tensors["inputs"]["validation"],
                               tensors["targets"]["validation"][label])            # :391
            if step in snapshot_steps:                                             # ADDED snapshot, same clone as :394
                snapshots[step] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            validation.append({"step": step, "own_validation_label_cross_entropy": ce,
                               "original_loop_validation_step": step % S.VALIDATE_EVERY == 0,
                               "snapshot_saved": step in snapshot_steps})          # :395-396 (no selection fields)
            S._synchronize(device)                                                 # :397
        if step == S.STEPS:                                                        # :399
            break                                                                  # :400
        model.train()                                                              # :401
        index = tensors["batches"][seed][step]                                     # :402
        logits = model(tensors["inputs"]["train"]["items"][index],
                       tensors["inputs"]["train"]["context"][index])               # :403
        loss = S.soft_cross_entropy(logits, tensors["targets"]["train"][label][index]).mean()  # :404
        if not bool(torch.isfinite(loss).item()):                                  # :405
            raise ValueError("Nonfinite student training loss")                     # :406
        optimizer.zero_grad(set_to_none=True)                                      # :407
        loss.backward()                                                            # :408
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)  # :409
        optimizer.step()                                                           # :410
        training.append({"step": step + 1, "soft_cross_entropy": float(loss.detach().item()),
                         "gradient_norm_before_clip": float(norm.item())})         # :412-413
    S._synchronize(device)                                                         # :414
    return initial, validation, training, snapshots, time.perf_counter() - started  # :415


def run_kind(device):
    return ("cpu" if device.type == "cpu" else "cuda") + "_rerun_of_17925_recipe"


def save_arm(recipe, out, architecture, label, seed, result, context):
    S = recipe
    initial, validation, training, snapshots, seconds = result
    name = arm_name(architecture, label, seed)
    folder = Path(out) / "arms" / name
    folder.mkdir(parents=True, exist_ok=False)
    their = context["histories_17925"][name]["metadata"]
    kind = run_kind(context["device"])
    by_step = {}
    for step in sorted(snapshots):
        state = snapshots[step]
        ce = next(row["own_validation_label_cross_entropy"] for row in validation if row["step"] == step)
        record = S._state_record(state)
        metadata = {
            "note": NOTE, "run_kind": kind, "arm": name, "architecture": architecture, "label": label, "seed": seed,
            "step": step, "optimizer_updates_applied": step, "snapshot_definition": SNAPSHOT_DEFINITION,
            "own_validation_label_cross_entropy": ce, "selected": False, "selection_rule_applied": None,
            "weights_identified_with_17925": step == 0 and initial == their["initial_state"],
            "platform_caveat": ("step 0 = initial weights (17925 initial_state digest checked); for step > 0 these "
                                "are this run's weights, not the weights 17925 (cuda:0, torch 2.5.1+cu121) had "
                                "at this step"),
            "state": record, "initial_state": initial,
            "parameters": S.architecture_plan()[architecture]["parameters"], "target_scale": context["scales"][label],
            "normalization_file": "normalization.npz", "normalization_sha256": context["normalization_sha256"],
            "recipe_source_sha256": context["recipe_sha256"], "device": str(context["device"]),
            # str(): torch.__version__ is a TorchVersion object, which weights_only loading rejects.
            "torch_version": str(torch.__version__), "scorer_inputs": ["items", "context"],
            "targets_enter_forward": False,
        }
        path = folder / f"snapshot_step{step:04d}.pt"
        with path.open("xb") as stream:
            torch.save({"model": state, "metadata": metadata}, stream)
        by_step[step] = {"snapshot_file": path.name, "snapshot_sha256": sha256_file(path),
                         "state_sha256": record["sha256"]}
    rows = [dict(row, **by_step.get(row["step"], {})) for row in validation]
    history = {
        "note": NOTE, "run_kind": kind, "arm": name, "architecture": architecture, "label": label, "seed": seed,
        "device": str(context["device"]), "snapshot_definition": SNAPSHOT_DEFINITION,
        "snapshot_steps": list(SNAPSHOT_STEPS), "validation_steps": list(VALIDATION_STEPS),
        "initial_state": initial, "initial_state_equals_17925": initial == their["initial_state"],
        "selected_step_17925": their["selected_step"], "target_scale": context["scales"][label],
        "parameters": S.architecture_plan()[architecture]["parameters"], "training_seconds": seconds,
        "validation": rows, "training": training,
    }
    write_json_new(folder / "history.json", history)
    return {"arm": name, "initial_state_equals_17925": history["initial_state_equals_17925"],
            "selected_step_17925": their["selected_step"], "training_seconds": seconds,
            "own_validation_label_cross_entropy": {str(row["step"]): row["own_validation_label_cross_entropy"]
                                                   for row in validation},
            "history_sha256": sha256_file(folder / "history.json")}


# ----------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels-dir", type=Path, required=True, help="17925 gpu/labels (train/, validation/)")
    parser.add_argument("--students-dir", type=Path, required=True, help="17925 gpu/students, read only")
    parser.add_argument("--out", type=Path, required=True, help="new output directory (must not exist)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--arms", default=None,
                        help="comma-separated arm names <architecture>_<label>_seed<seed>; default: set x "
                             + "/".join(DEFAULT_LABELS) + " x seeds 17/29/43")
    parser.add_argument("--include-independent", action="store_true",
                        help="also run the independent-architecture counterpart of every set arm")
    parser.add_argument("--inventory", type=Path, default=None,
                        help="optional 17925 gpu/artifact_sha256.json to verify every input file")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists() or out.is_symlink():
        raise FileExistsError("--out must be a new directory: " + str(out))
    recipe = load_recipe()
    device, interop = configure_torch(args.device)
    arms = resolve_arms(recipe, args.arms, args.include_independent)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    completed = []
    try:
        environment = environment_record(device, interop)
        inputs = verify_inputs(args.labels_dir, args.students_dir, args.inventory)
        data = load_fit_arguments(args.labels_dir, args.students_dir)
        prepared = prepare(recipe, data)
        checks = verify_against_17925(recipe, prepared, args.students_dir)
        recipe._write_npz(out / "normalization.npz", prepared["normalization"])  # bitwise equal to 17925's arrays
        histories = {arm_name(*arm): read_json(Path(args.students_dir) / (arm_name(*arm) + "_history.json"))
                     for arm in arms}
        config = {
            "purpose": "post-hoc plan 4.1 CPU part: early snapshots of the 17925 deletion-cost students",
            "run_kind": run_kind(device),
            "platform_caveat": ("17925 ran on cuda:0 (torch 2.5.1+cu121). Inputs, targets, permutations, minibatch "
                                "order and initial weights are bitwise identical here, but for step > 0 the weights "
                                "are this run's own; never mix them with 17925 checkpoints except at step 0."),
            "arguments": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
            "arms": [arm_name(*arm) for arm in arms], "snapshot_steps": list(SNAPSHOT_STEPS),
            "validation_steps": list(VALIDATION_STEPS), "snapshot_definition": SNAPSHOT_DEFINITION,
            "changes_vs_fit_students": [
                "snapshots (state_dict + metadata) at snapshot_steps",
                "no checkpoint selection; every snapshot kept",
                "own-label validation CE also at the extra snapshot steps",
                "only the chosen arms are run (arms are independent: fresh seeded init, fresh Adam, precomputed batches)",
            ],
            "reused_unchanged": ["validate_inputs", "validate_labels", "_validate_ids", "fit_normalization",
                                 "normalize_inputs", "training_label_scales", "soft_targets",
                                 "stable_parent_permutations", "minibatch_indices", "initialized_student",
                                 "TerminalScorer", "soft_cross_entropy", "_validation", "_state_record",
                                 "_synchronize", "_write_npz"],
            "copied": "per-arm inner loop step34_students.py:378-413 (train_arm in this file, line-cited)",
            "argument_construction": "run_step34_recovery1.py:241-248 via saved inputs.npz/labels.npz/states.json",
            "environment": environment, "inputs": inputs, "shared_artifacts_vs_17925": checks,
            "normalization_npz_sha256": sha256_file(out / "normalization.npz"),
            "hidden_parent_types_opened": False, "test_or_confirmation_data_opened": False,
        }
        write_json_new(out / "run_config.json", config)
        if not checks["all_equal"]:
            raise ValueError("Recomputed inputs differ from the 17925 exports; not a re-run of the recipe")
        tensors = to_tensors(recipe, prepared, device)
        context = {"device": device, "scales": prepared["scales"], "histories_17925": histories,
                   "normalization_sha256": config["normalization_npz_sha256"],
                   "recipe_sha256": checks["recipe_source_sha256"]}
        for architecture, label, seed in arms:
            result = train_arm(recipe, architecture, label, seed, tensors, device)
            if result[0] != histories[arm_name(architecture, label, seed)]["metadata"]["initial_state"]:
                raise ValueError("Initial weights differ from 17925: " + arm_name(architecture, label, seed))
            completed.append(save_arm(recipe, out, architecture, label, seed, result, context))
            print(f"[{time.strftime('%H:%M:%S')}] {completed[-1]['arm']}: "
                  + " ".join(f"{step}:{completed[-1]['own_validation_label_cross_entropy'][str(step)]:.6f}"
                             for step in (0, 100, 1000))
                  + f" ({completed[-1]['training_seconds']:.1f}s)", flush=True)
        write_json_new(out / "run_summary.json", {
            "status": "completed", "run_kind": run_kind(device), "arms": completed, "arm_count": len(completed),
            "snapshot_files": len(completed) * len(SNAPSHOT_STEPS), "elapsed_seconds": time.perf_counter() - started,
            "run_config_sha256": sha256_file(out / "run_config.json"),
            "hidden_parent_types_opened": False, "test_or_confirmation_data_opened": False})
    except BaseException as error:
        write_json_new(out / "run_stopped.json", {
            "status": "stopped", "error_type": type(error).__name__, "error": str(error),
            "completed_arms": [row["arm"] for row in completed], "elapsed_seconds": time.perf_counter() - started})
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
