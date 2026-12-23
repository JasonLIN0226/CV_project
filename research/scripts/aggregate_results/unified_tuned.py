"""Report post-selection fits against the original shared policy and matched controls."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results import unified_retention as base


ROOT = Path("runs/unified_tuning_20261220")
ORIGINAL = Path("runs/unified_retention_20261220")
DEFAULT = "Default sampled selector"
MEASURES = {
    "gate": ("risk", "stochastic_risk", "route_accuracy", "cue_kept"),
    "motion": ("risk", "stochastic_risk", "cue_pair"),
    "pusht": ("risk", "stochastic_risk", "early", "terminal"),
    "fetch": ("success", "stochastic_success", "both_roles"),
}


def lock(root, original):
    path = root / "selection.json"
    selected = base.read(path)
    protocol = base.digest(root / "protocol.md")
    base.check(selected["protocol"] == protocol, "Tuning protocol changed after selection")
    base.check(isinstance(selected["config"], dict) and selected["config"].get("name"),
               "Selection requires a named configuration")
    return dict(protocol=protocol, default_protocol=base.digest(original / "protocol.md"),
                selection=base.digest(path), config=selected["config"])


def verified(root, task, seed, receipt, sources):
    meta, rows = base.fit(root, task, seed)
    base.check(meta["selection"] == receipt["selection"] and meta["config"] == receipt["config"],
               f"Fit does not match the selection lock for {task}/{seed}")
    code = meta["sources"]
    base.check(code["default_protocol.md"] == receipt["default_protocol"], "Changed default protocol")
    for key in ("unified_tuned.py", "unified_retention.py", "sampled_risk.py", "unified_"+meta["env"]+".py"):
        base.check(sources.setdefault(key, code[key]) == code[key], f"Mixed fit sources for {key}")
    return meta, rows


def controls(original, task, fits, data):
    """Average matched default fits within each row, preserving row order and unit IDs."""
    metrics = MEASURES[task.split("/")[0]]
    values, receipts = {k: [] for k in metrics}, {}
    for seed, current in data.items():
        meta, previous = base.fit(original, task, seed)
        tuned = fits[str(seed)]
        for key in ("unified_retention.py", "sampled_risk.py", "unified_"+meta["env"]+".py"):
            base.check(meta["sources"][key] == tuned["sources"][key], f"Different default source {key}")
        for key in ("row", "group", "steps"):
            np.testing.assert_array_equal(current[key], previous[key])
        for key in ("actor_seed", "parameters", "feature_dim", "decisions", "visits", "steps"):
            base.check(meta[key] == tuned[key], f"Changed budget or initialization for {task}/{seed}, {key}")
        for key in metrics:
            values[key].append(previous[key])
        receipts[str(seed)] = {k: meta[k] for k in ("job", "policy", "records", "seconds", "forecasts", "peak_bytes")}
    return {k: {DEFAULT: np.mean(v, axis=0)} for k, v in values.items()}, receipts


def references(original, archive, task, item, data, notes):
    if task.startswith("gate/"):
        return base.gate_refs(original, task, data, item["fits"], notes)
    if task.startswith("pusht/"):
        return base.push_refs(task, data)
    if task == "fetch/pickup":
        return base.fetch_refs(archive, data)
    return base.motion_refs(archive, data)


def summarize(root, original, archive):
    receipt = lock(root, original)
    report = dict(**receipt, bootstrap_seed=base.BOOT, draws=base.DRAWS,
                  tasks={}, missing=[], missing_validation=[], issues=[], validation_notes=[])
    sources = {}
    for task in base.TASKS:
        preliminary = task == base.GATE_VALIDATION
        item = report["tasks"][task] = dict(fits={}, panels={}, preliminary=preliminary)
        data = {}
        for seed in base.SEEDS:
            if not (root / "fits" / task / str(seed) / "scores.json").is_file():
                report["missing_validation" if preliminary else "missing"].append(f"{task}/{seed}")
                continue
            meta, rows = verified(root, task, seed, receipt, sources)
            if data:
                for key in ("row", "steps", "group"):
                    np.testing.assert_array_equal(next(iter(data.values()))[key], rows[key])
            data[seed] = rows
            item["fits"][str(seed)] = meta
        if len(data) < len(base.SEEDS):
            continue
        notes = report["validation_notes"] if preliminary else report["issues"]
        try:
            refs, item["defaults"] = controls(original, task, item["fits"], data)
        except FileNotFoundError as exc:
            notes.append(f"{task} default comparison pending. Missing {exc.filename}")
            refs = {}
        try:
            other = references(original, archive, task, item, data, notes)
            for key, methods in other.items():
                refs.setdefault(key, {}).update(methods)
        except (FileNotFoundError, ValueError, AssertionError, KeyError) as exc:
            notes.append(f"{task} external comparisons unavailable. {str(exc)[:240]}")
        steps = next(iter(data.values()))["steps"]
        lengths = (25,) if preliminary else (25, 41) if task == "gate/both" else (None,)
        for length in lengths:
            mask = steps == length-2 if length else np.ones(len(steps), bool)
            item["panels"][str(length or "all")] = base.panel(data, mask, refs)
    primary = report["tasks"]["gate/both"]["fits"]
    validation = report["tasks"][base.GATE_VALIDATION]["fits"]
    shared = primary.keys() & validation.keys()
    for seed in shared:
        base.check(primary[seed]["policy"] == validation[seed]["policy"]
                   and ("validation_records" not in primary[seed] or
                        primary[seed]["validation_records"] == validation[seed]["records"]),
                   f"Gate checkpoints differ between validation and holdout for seed {seed}")
    report["primary_evaluations"] = base.PRIMARY_COUNT - len(report["missing"])
    report["preliminary_evaluations"] = len(validation)
    report["training_fits"] = report["primary_evaluations"] + len(validation) - len(shared)
    report["complete"] = not report["missing"] and not report["issues"]
    base.check(receipt == lock(root, original), "Selection lock changed during aggregation")
    return report


def markdown(report):
    lines = ["# Shared selector after tuning", "",
             f"All post-selection fits use **{report['config']['name']}** "
             "from the [locked configuration](selection.json) under the [tuning protocol](protocol.md). "
             "The comparison holds parameter counts, initialization seeds, decision budgets, data and frozen world models fixed. "
             "The pooling function, exploration schedule and learning rate were eligible for tuning. "
             "The default clean PushT fit at seed 17 ran on GPU, while the refit runs on CPU. "
             "The same seed can produce different samples on different devices.",
             "", "The intervals condition on the chosen configuration and fitted seeds. They do not account for "
             "hyperparameter search or multiple comparisons. Evaluation on previously inspected splits remains exploratory.",
             "", "## Paired changes from the default configuration", "",
             "Each difference subtracts the default from the tuned score. Lower loss and higher success or accuracy "
             "are preferable. Cue and role retention are diagnostics. Rates use percentages and differences use percentage points.",
             "", "| Task | Measure | Default | Tuned | Tuned minus default [95% CI] |",
             "|---|---|---:|---:|---:|"]
    # Render the detailed results with the same labels as the original report.
    # The default comparisons already have a dedicated table above.
    detail = {**report, "tasks": {}}
    for task, item in report["tasks"].items():
        panels = {}
        detail["tasks"][task] = {**item, "panels": panels}
        for length, values in item["panels"].items():
            title = base.TASKS[task][0] + (f", {length} frames" if length != "all" else "")
            comparisons = {}
            panels[length] = {**values, "comparisons": comparisons}
            for key, results in values["comparisons"].items():
                if DEFAULT in results:
                    row = results[DEFAULT]
                    lines.append(f"| {title} | {base.LABELS[key]} | {base.fmt(key, row['baseline'])} | "
                                 f"{base.fmt(key, values['metrics'][key]['mean'])} | "
                                 f"{base.interval(key, row['delta'], True)} |")
                others = {k: v for k, v in results.items() if k != DEFAULT}
                if others:
                    comparisons[key] = others
    if lines[-1].startswith("|---"):
        lines.append("| Pending complete paired fits | — | — | — | — |")
    lines.extend(["", "## Coverage and matched baseline comparisons", "",
                  base.markdown(detail).split("\n", 2)[2]])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--archive", type=Path, default=Path(os.environ.get("PUSHT_ARCHIVE_REPO",
                        f"/scratch/{os.environ.get('USER', '')}/CV_project")))
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    base.check(args.root.resolve() != args.original.resolve(), "Do not overwrite the original report")
    result = summarize(args.root, args.original, args.archive)
    for name, body in (("results.md", markdown(result)), ("summary.json", json.dumps(result, indent=2, allow_nan=False)+"\n")):
        target = args.root / name
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(body)
        tmp.replace(target)
        print("Saved", target)
    print("Pending", result["missing"], "Issues", result["issues"], "Validation", result["validation_notes"])
    if args.strict and not result["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
