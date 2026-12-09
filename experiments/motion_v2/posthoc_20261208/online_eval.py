"""事后探索性分析，未预登记。

Post-hoc plan section 4.2 (experiment 1): online irreversible B=2 evaluation of
deletion-cost student snapshots written by snapshots.py.

Unchanged 17925 evaluation path
-------------------------------
* ``step34_core.FrozenAssets(assets, dataset, step34_assets.json["artifact_sha256"],
  device, guard)`` loads the frozen readers, basis, decoder and features and
  hash-checks all 1239 files, exactly as run_step34_recovery1.py:221-222.  The
  inventory file must have the sha256 that protocol_step34_recovery1.json
  registered for it.
* Episodes: ``step34_core.groups(records, "validation")`` then
  ``assets.episode(rec, external)`` in the pair-major / sibling order of
  step34_core.evaluate_online (:500).  Long gap passes ``external = (long-gap
  dataset, longgap_features, index.json)`` as run_step34_recovery1.py:230.
* One run = ``step34_core.online_kept(assets, ep, policy, seed, student)`` for
  every episode (:527), then ``assets.losses(zip(episodes, kept))`` (:533) and
  success = both kept frames ``sufficient`` (:536).  Arrays are reshaped to
  [reader=3, pair=96, sibling=2, horizon=2] as in :535.
* A student is ``TerminalScorer(architecture)`` holding the snapshot weights,
  float32, eval mode, no gradients, plus 17925's ``students/normalization.npz``:
  what step34_students.load_student (:521-553) returns, minus the checks that
  only fit 17925's own checkpoint metadata (selected-step flags).  The snapshot
  state digest and normalization digest are checked instead.
* Deterministic settings of 17925 (run_step34_recovery1.py:203-205 and its
  sbatch): 4 threads, TF32 off, deterministic algorithms,
  CUBLAS_WORKSPACE_CONFIG=:4096:8 (set by the sbatch script).

Additions (none touches the evaluation itself)
----------------------------------------------
* Runs whose student weights have the same state digest as an earlier run in
  the same interval (step 0 is the same initial weights for every label of a
  seed) are not re-evaluated; the earlier run's arrays are copied bit for bit
  and the copy names its source (``duplicate_of``).
* Compact traces: for every deletion decision the clock, the three candidates
  and the deleted frame (17925 stored the same information as JSON rows).
* Per-episode evaluation metadata (query, t_c, end, sufficient mask) is saved
  once per interval so that the CPU-side summary never re-opens the datasets.
  It is used only for success and trajectory diagnostics, as in 17925.
* A wall-clock guard: before each run the remaining time must exceed 1.5x the
  slowest run so far; FrozenAssets/losses call the same guard and stop at the
  hard deadline.  Every finished run is written atomically, so a stopped or
  preempted job can be resumed with ``--resume`` without repeating finished
  runs (outputs are never overwritten).
* Attention sanity check (task doc 4.2.2) with --reference-17925: right after the
  attention baseline of an interval, its arrays are compared with 17925's
  raw losses (success equal, feature/position within ATTENTION_RTOL); on a
  mismatch the run stops before any student run (status
  stopped_attention_sanity_failed), so no GPU time goes to a broken path.
* Resume after a hard stop (SIGKILL, node loss, OOM; no status file written):
  the attempt number is 1 + the largest number of any status/environment
  attempt file, interrupted ``.partial`` writes included, so a killed
  attempt's number is never reused.  A run ``.npz`` without its ``.json``
  (killed between the two renames) is renamed to ``.npz.orphan_attempt<N>``
  and evaluated again; an interrupted ``episodes.npz.partial`` is removed.
  Nothing finished is deleted or overwritten; the status file lists what was
  set aside and which earlier attempts ended without a status file.

Hidden parent types are never opened here.  No confirmation/test data are
opened or generated; only the 96 ordinary and 96 long-gap validation pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import signal
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

NOTE = "事后探索性分析，未预登记"
HERE = Path(__file__).resolve().parent
MOTION = HERE.parent
REPO = MOTION.parents[1]
SEEDS = (17, 29, 43)
LABELS = ("local_position", "use_time_position", "local_feature", "use_time_feature",
          "shuffle_local_position", "future_attention")
DEFAULT_STEPS = (0, 100, 50, 150, 300, 1000)  # evaluation order (most informative first)
INTERVALS = ("ordinary", "long_gap")
PAIRS = 96

# Hashes recorded in the repository (verified on Burst on 2026-12-08, section 3).
ASSET_INVENTORY_SHA256 = "93b336d68c8b9316f6c1d522ffc6e07c84ab58463be43dda9c1d0a20ae786a11"  # protocol_step34_recovery1.json
ORDINARY_MANIFEST_SHA256 = "9ac43b81eb75456e17f3542e64e8a0ab58282207752ae3712836f6d2ea20032a"  # protocol_step2_deployment_v2_3_1.json
LONGGAP_MANIFEST_SHA256 = "18185ffb796ff954d6d577f0bf134aea22febc54899400411a98e6fe36334925"  # results/motion_v2/step3_4/cpu/status.json
EXPORT_INVENTORY = ("results/motion_v2/step3_4_recovery1/terminal_evidence/repo/results/motion_v2/"
                    "step3_4_recovery1/gpu/artifact_sha256.json")

STOP = {"signal": None}
ATTENTION_RTOL = 1e-3  # attention sanity check vs 17925 (see attention_sanity)
ATTEMPT_FILE = re.compile(r"(status|environment)_attempt_(\d+)\.json(\.partial)?")


def _on_signal(signum, frame):
    # Slurm (proctrack/cgroup) signals only the batch shell on scancel or at the time limit; the sbatch
    # wrappers forward that SIGTERM here and wait, so the guard stops after the current episode.
    STOP["signal"] = int(signum)


class Guard:
    """Callable budget guard handed to FrozenAssets (it calls budget())."""

    def __init__(self, deadline_seconds):
        self.started = time.monotonic()
        self.deadline = float(deadline_seconds)

    def elapsed(self):
        return time.monotonic() - self.started

    def remaining(self):
        return self.deadline - self.elapsed()

    def __call__(self, *args, **kwargs):
        if STOP["signal"] is not None:
            raise RuntimeError("stopped by signal " + str(STOP["signal"]))
        if self.remaining() <= 0:
            raise TimeoutError("wall-clock deadline of %.0f s reached" % self.deadline)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_new(path, value):
    path = Path(path)
    if "note" in value and next(iter(value)) != "note":
        raise ValueError("note must be the first key")
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    if path.exists():
        raise FileExistsError(str(path))
    os.replace(tmp, path)


def write_npz_new(path, **arrays):
    import numpy as np
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    if path.exists():
        raise FileExistsError(str(path))
    os.replace(tmp, path)


def attempt_files(out):
    """{attempt number: [file names]} over every status/environment attempt file, .partial leftovers included."""
    found = {}
    for path in Path(out).iterdir():
        match = ATTEMPT_FILE.fullmatch(path.name)
        if match:
            found.setdefault(int(match.group(2)), []).append(path.name)
    return {number: sorted(names) for number, names in sorted(found.items())}


def recover_interrupted_writes(out, attempt):
    """--resume only: leftovers of an earlier attempt of this folder that was hard-stopped between two writes.

    * runs/<interval>/<run>.npz without <run>.json (killed after the npz rename, before the json rename): renamed
      to <run>.npz.orphan_attempt<attempt>, so the run is evaluated again (deterministic) and written as usual.
    * runs/<interval>/episodes.npz.partial without episodes.npz (killed while writing the episode metadata):
      removed; the metadata is rebuilt and written by this attempt.
    Finished files (a run with its .json, episodes.npz) are never touched.
    """
    moved, removed = [], []
    root = Path(out) / "runs"
    if not root.is_dir():
        return moved, removed
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for npz in sorted(folder.glob("*.npz")):
            if npz.name == "episodes.npz" or npz.with_suffix(".json").exists():
                continue
            target = npz.with_name(f"{npz.name}.orphan_attempt{attempt}")
            if target.exists():
                raise FileExistsError(str(target))
            os.rename(npz, target)
            moved.append(f"{folder.name}/{npz.name} -> {target.name}")
        partial = folder / "episodes.npz.partial"
        if partial.exists() and not (folder / "episodes.npz").exists():
            partial.unlink()
            removed.append(f"{folder.name}/{partial.name}")
    return moved, removed


def is_attention(run):
    return run["kind"] == "baseline" and run.get("policy") == "attention"


def attention_sanity(reference_dir, interval, arrays, pair_ids):
    """Task doc 4.2.2: the attention baseline must reproduce 17925 (ordinary success 100%, h3 position MSE
    0.00914680).  Compared array by array with run 0 of 17925's online/<interval>/raw_losses/baseline_attention.npz
    (attention is deterministic; 17925 stored three identical runs): success equal, feature and position within a
    relative ATTENTION_RTOL (CPU smoke tests differ from the A100 by ~1e-4; the same A100 stack should give 0)."""
    import numpy as np
    path = Path(reference_dir) / "online" / interval / "raw_losses" / "baseline_attention.npz"
    pairs = len(pair_ids)
    with np.load(path, allow_pickle=False) as f:
        theirs = {k: f[k] for k in f.files}
    record = {"reference": str(path), "reference_sha256": sha256_file(path), "pairs_compared": pairs}
    if not np.array_equal(np.asarray(theirs["pair_ids"][:pairs]).astype(str), np.asarray(pair_ids).astype(str)):
        return dict(record, passed=False, reason="pair ids differ")
    ok = bool(np.array_equal(np.asarray(arrays["success"]), theirs["success"][0][:pairs]))
    record["success_equal"] = ok
    record["success_rate"] = float(np.asarray(arrays["success"]).mean())
    record["success_rate_17925"] = float(theirs["success"][0][:pairs].mean())
    worst = 0.0
    for key in ("feature", "position"):
        a = np.asarray(arrays[key], np.float64)
        b = np.asarray(theirs[key][0][:, :pairs], np.float64)
        if a.shape != b.shape:
            return dict(record, passed=False, reason=f"{key} shape {a.shape} vs {b.shape}")
        rel = float((np.abs(a - b) / np.maximum(np.abs(b), 1e-12)).max())
        record[key] = {"bitwise_equal": bool(np.array_equal(arrays[key], theirs[key][0][:, :pairs])),
                       "max_abs_diff": float(np.abs(a - b).max()), "max_rel_diff": rel}
        worst = max(worst, rel)
    record["position_mse_h3_mean"] = float(np.asarray(arrays["position"], np.float64)[..., 0].mean())
    record["position_mse_h3_mean_17925"] = float(np.asarray(theirs["position"][0][:, :pairs], np.float64)[..., 0].mean())
    record["max_rel_diff"] = worst
    record["passed"] = ok and worst <= ATTENTION_RTOL
    return record


def load_core():
    key = "_posthoc_online_step34_core"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, MOTION / "step34_core.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def configure_torch(device_name):
    import torch
    if device_name.startswith("cuda"):
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise RuntimeError("CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before Python starts (as in 17925)")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(4)
        interop = "set_num_interop_threads(4) applied"
    except RuntimeError as error:
        interop = "set_num_interop_threads(4) not applied: " + str(error)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return interop


def environment(device_name, interop):
    import numpy
    import torch
    record = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "hostname": platform.node(), "numpy": numpy.__version__, "torch": str(torch.__version__),
              "torch_cuda_build": torch.version.cuda, "device": device_name,
              "torch_num_threads": torch.get_num_threads(), "interop": interop,
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
              "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
              "env": {k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "SLURM_JOB_ID", "SLURM_JOB_PARTITION",
                                                     "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")}}
    if device_name.startswith("cuda"):
        record["cuda_device_name"] = torch.cuda.get_device_name(0)
        record["cuda_device_capability"] = list(torch.cuda.get_device_capability(0))
    return record


def plan_runs(intervals, steps, labels, seeds, baselines, exported):
    runs = []
    for interval in intervals:
        for name in baselines:
            runs.append({"interval": interval, "name": "baseline_" + name, "kind": "baseline", "policy": name,
                         "seed": SEEDS[0]})
        for arm in exported:
            runs.append({"interval": interval, "name": "exported17925_" + arm, "kind": "exported17925", "arm": arm})
        for step in steps:
            for label in labels:
                for seed in seeds:
                    runs.append({"interval": interval, "name": f"set_{label}_seed{seed}_step{step:04d}",
                                 "kind": "snapshot", "architecture": "set", "label": label, "seed": seed,
                                 "step": step})
    return runs


def load_normalization(S, path):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        normalization = {key: archive[key].copy() for key in archive.files}
    S._validate_normalization(normalization)
    return normalization


def load_snapshot(S, snapshots_dir, run, normalization_sha256, device):
    import torch
    arm = f"{run['architecture']}_{run['label']}_seed{run['seed']}"
    path = Path(snapshots_dir) / "arms" / arm / f"snapshot_step{run['step']:04d}.pt"
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if set(checkpoint) != {"model", "metadata"}:
        raise ValueError("unexpected snapshot schema: " + str(path))
    metadata = checkpoint["metadata"]
    expected = {"architecture": run["architecture"], "label": run["label"], "seed": run["seed"], "step": run["step"]}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("snapshot identity differs: " + str(path))
    if S._state_record(checkpoint["model"]) != metadata["state"]:
        raise ValueError("snapshot tensor digest differs: " + str(path))
    if metadata["normalization_sha256"] != normalization_sha256:
        raise ValueError("snapshot was trained with a different normalization: " + str(path))
    model = S.TerminalScorer(metadata["architecture"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    info = {"snapshot_file": str(path), "snapshot_sha256": sha256_file(path),
            "state_sha256": metadata["state"]["sha256"], "snapshot_run_kind": metadata.get("run_kind"),
            "own_validation_label_cross_entropy": metadata.get("own_validation_label_cross_entropy")}
    return model, info


def load_exported(S, students_dir, arm, device):
    model, normalization, metadata = S.load_student(Path(students_dir) / (arm + ".pt"), device)
    info = {"checkpoint_file": str(Path(students_dir) / (arm + ".pt")), "selected_step": metadata["selected_step"],
            "state_sha256": metadata["selected_state"]["sha256"]}
    return model, normalization, info


def compact_trace(trace):
    """(clock, kept_before, arrival, selected) rows -> deletion decisions only."""
    clocks, pools, deleted = [], [], []
    for clock, before, arrival, selected in trace:
        pool = list(before) + [arrival]
        if len(pool) == 3:
            gone = sorted(set(pool) - set(selected))
            if len(gone) != 1:
                raise ValueError("a B=2 decision must delete exactly one candidate")
            clocks.append(int(clock))
            pools.append(sorted(int(t) for t in pool))
            deleted.append(int(gone[0]))
    return clocks, pools, deleted


def evaluate(core, assets, episodes, policy, seed, student, guard):
    import numpy as np
    kept_all, offsets, clocks, pools, deleted = [], [0], [], [], []
    for ep in episodes:
        kept, trace = core.online_kept(assets, ep, policy, seed, student)
        if trace and tuple(trace[-1][3]) != tuple(kept):
            raise ValueError("trace does not end with the kept frames")
        c, p, d = compact_trace(trace)
        clocks += c
        pools += p
        deleted += d
        offsets.append(len(clocks))
        kept_all.append([int(t) for t in kept])
        guard()
    pairs = len(episodes) // 2  # 96 except in a --limit-pairs smoke test
    loss = assets.losses(list(zip(episodes, kept_all)))
    feature = loss["feature"].reshape(3, pairs, 2, 2)
    position = loss["position"].reshape(3, pairs, 2, 2)
    success = np.array([len(kept) == 2 and bool(np.all(ep["meta"]["sufficient"][kept]))
                        for ep, kept in zip(episodes, kept_all)]).reshape(pairs, 2)
    return {"feature": feature, "position": position, "success": success,
            "kept": np.asarray(kept_all, np.int64),
            "decision_offsets": np.asarray(offsets, np.int64),
            "decision_clock": np.asarray(clocks, np.int32),
            "decision_pool": np.asarray(pools, np.int32).reshape(-1, 3),
            "decision_deleted": np.asarray(deleted, np.int32)}


def episode_metadata(episodes, pair_ids):
    import numpy as np
    width = max(len(ep["meta"]["sufficient"]) for ep in episodes)
    sufficient = np.zeros((len(episodes), width), bool)
    visible = np.zeros((len(episodes), width), bool)
    for i, ep in enumerate(episodes):
        n = len(ep["meta"]["sufficient"])
        sufficient[i, :n] = ep["meta"]["sufficient"]
        visible[i, :n] = ep["meta"]["visible"]
    return {"episode_ids": np.asarray([ep["rec"]["id"] for ep in episodes]),
            "pair_ids": np.asarray(pair_ids),
            "query": np.asarray([ep["rec"]["query"] for ep in episodes], np.int64),
            "frames": np.asarray([len(ep["meta"]["sufficient"]) for ep in episodes], np.int64),
            "t_c": np.asarray([int(ep["meta"]["t_c"]) for ep in episodes], np.int64),
            "end": np.asarray([int(ep["meta"]["end"]) for ep in episodes], np.int64),
            "sufficient": sufficient, "visible": visible}


def verify_file(path, expected, what):
    got = sha256_file(path)
    if got != expected:
        raise ValueError(f"{what} sha256 {got} differs from the recorded {expected}")
    return got


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    parser.add_argument("--assets", type=Path, required=True, help="16614 frozen asset folder (read only)")
    parser.add_argument("--dataset", type=Path, required=True, help="ordinary train/validation dataset (read only)")
    parser.add_argument("--longgap-dataset", type=Path, required=True, help="long-gap validation dataset (read only)")
    parser.add_argument("--longgap-features", type=Path, required=True, help="17925 gpu/longgap_features (read only)")
    parser.add_argument("--students-dir", type=Path, required=True, help="17925 gpu/students (read only)")
    parser.add_argument("--snapshots", type=Path, default=None, help="snapshots.py output folder")
    parser.add_argument("--steps", default=",".join(map(str, DEFAULT_STEPS)))
    parser.add_argument("--labels", default=",".join(LABELS))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--intervals", default=",".join(INTERVALS))
    parser.add_argument("--baselines", default="attention", help="comma list of step34_core baselines, or empty")
    parser.add_argument("--exported-17925", default="", help="comma list of 17925 student arms (smoke test)")
    parser.add_argument("--limit-pairs", type=int, default=None, help="smoke test only: first N pairs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deadline-seconds", type=float, default=3300.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue an earlier run of the same config")
    parser.add_argument("--reference-17925", type=Path, default=None,
                        help="17925 gpu folder: the attention baseline of each interval must reproduce its "
                             "online/<interval>/raw_losses/baseline_attention.npz, else the run stops before any "
                             "student run of that interval (task doc 4.2.2 sanity check)")
    args = parser.parse_args(argv)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, _on_signal)
    guard = Guard(args.deadline_seconds)

    intervals = [x for x in args.intervals.split(",") if x]
    steps = [int(x) for x in args.steps.split(",") if x]
    labels = [x for x in args.labels.split(",") if x]
    seeds = [int(x) for x in args.seeds.split(",") if x]
    baselines = [x for x in args.baselines.split(",") if x]
    exported = [x for x in args.exported_17925.split(",") if x]
    if not set(intervals) <= set(INTERVALS) or not set(labels) <= set(LABELS) or not set(seeds) <= set(SEEDS):
        raise ValueError("unknown interval/label/seed")
    if steps and labels and args.snapshots is None:
        raise ValueError("--snapshots is required for snapshot runs")
    if args.limit_pairs is not None and not 1 <= args.limit_pairs <= PAIRS:
        raise ValueError("--limit-pairs must be 1..96")
    smoke = args.limit_pairs is not None
    runs = plan_runs(intervals, steps, labels, seeds, baselines, exported)

    config = {"note": NOTE, "purpose": "post-hoc plan 4.2: online B=2 evaluation of student snapshots",
              "assets": str(args.assets.resolve()), "dataset": str(args.dataset.resolve()),
              "longgap_dataset": str(args.longgap_dataset.resolve()),
              "longgap_features": str(args.longgap_features.resolve()),
              "students_dir": str(args.students_dir.resolve()),
              "snapshots": str(args.snapshots.resolve()) if args.snapshots else None,
              "intervals": intervals, "steps": steps, "labels": labels, "seeds": seeds, "baselines": baselines,
              "exported_17925": exported, "limit_pairs": args.limit_pairs, "smoke_test_only": smoke,
              "device": args.device, "runs": [r["interval"] + "/" + r["name"] for r in runs],
              "code_sha256": {name: sha256_file(MOTION / name) for name in
                              ("step34_core.py", "step34_students.py", "reader_v2.py")},
              "this_file_sha256": sha256_file(Path(__file__)),
              "reference_17925": str(args.reference_17925.resolve()) if args.reference_17925 else None,
              "attention_sanity_tolerance": {"success": "equal", "feature_position_max_rel_diff": ATTENTION_RTOL},
              "test_or_confirmation_data_opened": False, "hidden_parent_types_opened": False}
    out = args.out
    if args.resume:
        previous = json.loads((out / "run_config.json").read_text())
        if {k: v for k, v in previous.items() if k != "this_file_sha256"} != \
                {k: v for k, v in json.loads(json.dumps(config)).items() if k != "this_file_sha256"}:
            raise ValueError("--resume requires the identical configuration")
        # Every per-attempt file counts, .partial included: a hard-stopped attempt wrote its environment file
        # (and possibly a .partial) but no status file, and its number must not be reused.
        earlier = attempt_files(out)
        attempt = 1 + max(earlier, default=0)
    else:
        if out.exists():
            raise FileExistsError("output exists; pass --resume to continue it, never overwrite")
        out.mkdir(parents=True)
        write_json_new(out / "run_config.json", config)
        earlier = {}
        attempt = 1
    status = {"note": NOTE, "attempt": attempt, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "status": "started", "completed_runs": [], "copied_runs": [], "skipped_existing_runs": [],
              "run_seconds": {}, "smoke_test_only": smoke}
    if args.resume:
        status["earlier_attempt_files"] = {str(number): names for number, names in earlier.items()}
        status["earlier_attempts_without_status_file"] = [
            number for number, names in earlier.items() if f"status_attempt_{number}.json" not in names]
        status["orphan_run_files_set_aside"] = []
        status["interrupted_partial_files_removed"] = []
    try:
        interop = configure_torch(args.device)
        write_json_new(out / f"environment_attempt_{attempt}.json", dict({"note": NOTE}, **environment(args.device, interop)))
        if args.resume:
            moved, removed = recover_interrupted_writes(out, attempt)
            status["orphan_run_files_set_aside"] += moved
            status["interrupted_partial_files_removed"] += removed
        import numpy as np
        core = load_core()
        S = core.module("step34_students")

        # --- inputs, each against a hash recorded in the repository ---------------------------------------
        inventory_path = MOTION / "step34_assets.json"
        verify_file(inventory_path, ASSET_INVENTORY_SHA256, "step34_assets.json")
        verify_file(args.dataset / "manifest.json", ORDINARY_MANIFEST_SHA256, "ordinary manifest")
        verify_file(args.longgap_dataset / "manifest.json", LONGGAP_MANIFEST_SHA256, "long-gap manifest")
        export_inventory = json.loads((REPO / EXPORT_INVENTORY).read_text())
        verify_file(args.longgap_features / "index.json", export_inventory["longgap_features/index.json"],
                    "longgap_features/index.json")
        normalization_path = args.students_dir / "normalization.npz"
        normalization_sha = verify_file(normalization_path, export_inventory["students/normalization.npz"],
                                        "students/normalization.npz")
        normalization = load_normalization(S, normalization_path)
        snapshot_normalization_sha = None
        if args.snapshots is not None and steps and labels:
            # snapshots.py rewrites normalization.npz from the same train inputs; the file bytes may differ
            # from the 17925 file (zip metadata) but every array must be bitwise equal to 17925's.
            own = args.snapshots / "normalization.npz"
            mine = load_normalization(S, own)
            if set(mine) != set(normalization) or any(mine[k].dtype != normalization[k].dtype
                                                      or not np.array_equal(mine[k], normalization[k]) for k in mine):
                raise ValueError("snapshot-run normalization arrays differ from 17925 students/normalization.npz")
            snapshot_normalization_sha = sha256_file(own)
            status["snapshot_normalization_arrays_equal_17925"] = True

        started = time.monotonic()
        expected = json.loads(inventory_path.read_text())["artifact_sha256"]
        assets = core.FrozenAssets(args.assets, args.dataset, expected, args.device, guard)
        status["frozen_assets_seconds"] = time.monotonic() - started
        status["frozen_asset_files_verified"] = len(expected)

        episodes_by_interval = {}
        for interval in intervals:
            if interval == "ordinary":
                records, external = assets.store.manifest["records"], None
            else:
                manifest = json.loads((args.longgap_dataset / "manifest.json").read_text())
                index = json.loads((args.longgap_features / "index.json").read_text())
                records, external = manifest["records"], (args.longgap_dataset, args.longgap_features, index)
            pairs = core.groups(records, "validation")
            if len(pairs) != PAIRS:
                raise ValueError("expected 96 validation pairs")
            if smoke:
                pairs = pairs[:args.limit_pairs]
            episodes = [assets.episode(r, external) for pair in pairs for r in pair]
            pair_ids = [pair[0]["pair"] for pair in pairs]
            episodes_by_interval[interval] = (episodes, pair_ids)
            folder = out / "runs" / interval
            folder.mkdir(parents=True, exist_ok=True)
            meta = episode_metadata(episodes, pair_ids)
            path = folder / "episodes.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    if any(not np.array_equal(old[k], v) for k, v in meta.items()):
                        raise ValueError("episode metadata differs from the earlier attempt")
            else:
                write_npz_new(path, **meta)

        seen = {}  # (interval, state digest) -> run name
        for interval in intervals:
            for path in sorted((out / "runs" / interval).glob("*.json")):
                info = json.loads(path.read_text())
                if info.get("state_sha256"):
                    seen.setdefault((interval, info["state_sha256"]), info["name"])
        slowest = {interval: 0.0 for interval in intervals}
        for run in runs:
            interval, name = run["interval"], run["name"]
            episodes, pair_ids = episodes_by_interval[interval]
            folder = out / "runs" / interval
            if (folder / (name + ".json")).exists():
                info = json.loads((folder / (name + ".json")).read_text())
                if sha256_file(folder / (name + ".npz")) != info["npz_sha256"]:
                    raise ValueError("finished run file changed: " + name)
                status["skipped_existing_runs"].append(interval + "/" + name)
                if is_attention(run) and args.reference_17925 is not None:
                    with np.load(folder / (name + ".npz"), allow_pickle=False) as old:
                        check = attention_sanity(args.reference_17925, interval, {k: old[k] for k in old.files},
                                                 pair_ids)
                    status.setdefault("attention_sanity", {})[interval] = check
                    if not check["passed"]:
                        status["status"] = "stopped_attention_sanity_failed"
                        status["stopped_before_run"] = "after " + interval + "/" + name
                        break
                continue
            for leftover in folder.glob(name + ".*.partial"):
                leftover.unlink()  # an interrupted write of this run (own output only)
                status.setdefault("interrupted_partial_files_removed", []).append(f"{interval}/{leftover.name}")
            if guard.remaining() < 1.5 * max(slowest[interval], 1.0):
                status["status"] = "stopped_time_guard"
                status["stopped_before_run"] = interval + "/" + name
                break
            guard()
            t0 = time.monotonic()
            info = {"note": NOTE, "name": name, "interval": interval, "kind": run["kind"],
                    "pairs": len(pair_ids), "smoke_test_only": smoke}
            if run["kind"] == "baseline":
                student, policy, seed = None, run["policy"], run["seed"]
                info.update(policy=policy, rng_seed=seed, state_sha256=None)
            elif run["kind"] == "exported17925":
                model, norm, extra = load_exported(S, args.students_dir, run["arm"], assets.device)
                student, policy, seed = (model, norm, None), "student", int(run["arm"].split("seed")[-1])
                info.update(extra, policy=policy, rng_seed=seed)
                info["exported_state_sha256"] = info.pop("state_sha256")
                info["state_sha256"] = None  # never de-duplicated: the smoke test must really run it
            else:
                model, extra = load_snapshot(S, args.snapshots, run, snapshot_normalization_sha, assets.device)
                student, policy, seed = (model, normalization, None), "student", run["seed"]
                info.update(extra, policy=policy, rng_seed=seed, architecture=run["architecture"],
                            label=run["label"], seed=run["seed"], step=run["step"])
            source = seen.get((interval, info["state_sha256"])) if info["state_sha256"] else None
            if source is not None:
                with np.load(folder / (source + ".npz"), allow_pickle=False) as old:
                    arrays = {k: old[k].copy() for k in old.files}
                info["duplicate_of"] = source
                info["duplicate_reason"] = "identical student weights (state digest); evaluation is deterministic"
                status["copied_runs"].append(interval + "/" + name)
            else:
                arrays = evaluate(core, assets, episodes, policy, seed, student, guard)
                arrays["pair_ids"] = np.asarray(pair_ids)
                info["duplicate_of"] = None
                if info["state_sha256"]:
                    seen[(interval, info["state_sha256"])] = name
            seconds = time.monotonic() - t0
            write_npz_new(folder / (name + ".npz"), **arrays)
            info.update(seconds=seconds, npz_sha256=sha256_file(folder / (name + ".npz")),
                        success_rate=float(arrays["success"].mean()),
                        position_mse_mean_h3_h6=[float(x) for x in arrays["position"].mean(axis=(0, 1, 2))])
            write_json_new(folder / (name + ".json"), info)
            if info["duplicate_of"] is None:
                slowest[interval] = max(slowest[interval], seconds)
            status["completed_runs"].append(interval + "/" + name)
            status["run_seconds"][interval + "/" + name] = seconds
            print(json.dumps({"run": interval + "/" + name, "seconds": round(seconds, 2),
                              "success": info["success_rate"], "copied": info["duplicate_of"] is not None,
                              "elapsed": round(guard.elapsed(), 1)}), flush=True)
            if is_attention(run) and args.reference_17925 is not None:
                check = attention_sanity(args.reference_17925, interval, arrays, pair_ids)
                status.setdefault("attention_sanity", {})[interval] = check
                print(json.dumps({"attention_sanity": interval, "passed": check["passed"],
                                  "max_rel_diff": check.get("max_rel_diff")}), flush=True)
                if not check["passed"]:  # do not spend GPU time on students when the attention path is off
                    status["status"] = "stopped_attention_sanity_failed"
                    status["stopped_before_run"] = "after " + interval + "/" + name
                    break
        else:
            status["status"] = "completed"
    except BaseException as exc:  # record and re-raise; finished runs stay valid
        import traceback
        status.update(status="stopped", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc())
        raise
    finally:
        status["elapsed_seconds"] = guard.elapsed()
        status["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status["signal"] = STOP["signal"]
        write_json_new(out / f"status_attempt_{attempt}.json", status)
    return 0 if status["status"] == "completed" else 3


if __name__ == "__main__":
    sys.exit(main())
