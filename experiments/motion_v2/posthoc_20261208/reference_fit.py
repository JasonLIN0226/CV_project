"""事后探索性分析，未预登记。

Same-platform reference for check_reproduction.py: runs the ORIGINAL,
unmodified experiments/motion_v2/step34_students.fit_students (all 54 arms,
original step-0..1000 validation and checkpoint rule) on exactly the inputs
snapshots.py uses, on the machine/torch build where snapshots.py runs.

Why: 17925 trained on cuda:0 (torch 2.5.1+cu121), so its histories cannot
test bit-exactness of a CPU re-run (review finding F2).  Comparing
snapshots.py with this run tests that the copied loop in snapshots.py
reproduces the original loop bit for bit on the same platform (validation CE
at 0,100,...,1000, all 1000 logged training losses, and the selected weights
when the selected step is also a snapshot step).

The only runtime change is output formatting: the module attribute
``_write_json`` is replaced by a writer that emits the same key-sorted content
with "note" as the first key (the post-hoc JSON rule).  fit_students itself,
its arithmetic and its selection are untouched.  The budget callback is a
no-op (the original budget only raises to stop; step34_students.py:298-301).

Usage::

    python -I -B experiments/motion_v2/posthoc_20261208/reference_fit.py \
        --labels-dir .../gpu/labels --students-dir .../gpu/students --out NEW_DIR [--device cpu|cuda]

No hidden parent types and no confirmation/test data are opened.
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
NOTE = common.NOTE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--students-dir", type=Path, required=True, help="17925 gpu/students, read only")
    parser.add_argument("--out", type=Path, required=True, help="new output directory (must not exist)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists() or out.is_symlink():
        raise FileExistsError("--out must be a new directory: " + str(out))
    recipe = common.load_recipe()
    if common.sha256_file(common.STUDENTS_SOURCE) != common.read_json(args.students_dir / "provenance.json")["source_sha256"]:
        raise ValueError("step34_students.py differs from the source used by 17925")
    device, interop = common.configure_torch(args.device)
    data = common.load_fit_arguments(args.labels_dir, args.students_dir)

    def note_first_write_json(path, value):
        # Formatting only: same key-sorted content as step34_students._write_json (:55-58), "note" first.
        ordered = {"note": NOTE}
        ordered.update(json.loads(json.dumps(value, sort_keys=True, allow_nan=False)))
        with Path(path).open("x", encoding="utf-8") as stream:
            json.dump(ordered, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")

    recipe._write_json = note_first_write_json
    started = time.perf_counter()
    summary = recipe.fit_students(data["train"]["inputs"], data["validation"]["inputs"],
                                  data["train"]["labels"], data["validation"]["labels"],
                                  data["train"]["ids"], data["validation"]["ids"],
                                  out, device, lambda **kwargs: None)
    common.write_json_new(out / "reference_fit_run.json", {
        "purpose": "same-platform reference: original unmodified fit_students on the snapshot inputs",
        "run_kind": ("cpu" if device.type == "cpu" else "cuda") + "_rerun_of_17925_recipe_original_fit_students",
        "arguments": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "environment": common.environment_record(device, interop),
        "write_json_replaced_for_note_first_key_only": True, "budget_callback": "no-op",
        "step0_selected_arms": len(summary["step0_selected_arms"]), "elapsed_seconds": time.perf_counter() - started,
        "hidden_parent_types_opened": False, "test_or_confirmation_data_opened": False})
    print(json.dumps({"note": NOTE, "out": str(out), "arms": summary["arm_count"],
                      "step0_selected_arms": len(summary["step0_selected_arms"]),
                      "elapsed_seconds": summary["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
