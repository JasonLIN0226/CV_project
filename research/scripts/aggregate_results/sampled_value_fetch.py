"""Paired replay of sampled value policies on the modified FetchSlide bank."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results import unified_retention as base, unified_tuned as tuned
from scripts.aggregate_results.unified_fetch_diagnostic import analyze


REFERENCE = "Tuned sampled policy gradient"
METRICS = ("both_roles", "viable_pair", "loaded_pair", "tied", "success")
TRAIN = "b729288fc01f184a40b5016e9e62e212f9f61263ae6b556e72cd362b7e792aed"
TEST = "13d8f2663d25f15384752a5227ee8c3d3d8e3cd1529c10f8d42d70062499ba41"


def load_fit(root, name, seed):
    folder = root / "fits" / name / str(seed)
    meta = base.read(folder / "scores.json")
    base.check(meta["name"] == name and meta["seed"] == seed, f"Wrong fit at {folder}")
    for key, filename in (("policy", "policy.pt"), ("records", "records.npz")):
        base.check(meta[key] == base.digest(folder / filename), f"Changed {folder / filename}")
    for key in ("seconds", "forecasts", "visits", "decisions", "parameters", "peak_rss_kb"):
        base.check(np.isfinite(meta[key]) and meta[key] > 0, f"Invalid {key} in {folder}")
    return meta, base.arrays(folder / "records.npz")


def validate(rows, x, y, model):
    n = len(x)
    for key in ("row", "group", "steps", "risk", "success", "both_roles", "command"):
        base.check(rows[key].shape == (n,), f"Expected one {key} per inventory")
    np.testing.assert_array_equal(rows["row"], np.arange(2304, 2304+n))
    np.testing.assert_array_equal(rows["group"], np.arange(n)//128)
    np.testing.assert_array_equal(rows["steps"], np.full(n, 14))
    kept, command = rows["kept"], rows["command"]
    base.check(kept.shape == (n, 2) and kept.dtype.kind in "iu"
               and np.all((kept >= 0) & (kept < 16)) and np.all(kept[:, 0] < kept[:, 1]),
               "Invalid two-slot archive")
    base.check(command.shape == (n,) and command.dtype.kind in "iu"
               and np.all((command >= 0) & (command < 64)), "Invalid action")
    np.testing.assert_array_equal(rows["success"], y[np.arange(n), command])
    np.testing.assert_array_equal(rows["risk"], 1.0 - rows["success"])
    np.testing.assert_array_equal(rows["both_roles"], (kept[:, 0] < 8) & (kept[:, 1] >= 8))
    return analyze(x, y, model, kept.astype(int), command.astype(int))[:len(METRICS)]


def archived(bank, model):
    x, y = bank["x"], bank["y"]
    controls = {}
    for key, label in base.FETCH.items():
        success = bank["fixture_" + key]
        base.check(success.shape == (64,) and np.all((success >= 0) & (success <= 1)),
                   f"Invalid fixture scores for {key}")
        controls[label] = {"success": success}
        if key in ("future_regret", "fixed_regret", "warm_imitation", "cold_imitation"):
            tags = [key] if key+"_action" in bank else [f"{key}_{seed}" for seed in base.SEEDS]
            runs = [analyze(x, y, model, (bank[t+"_memory"] >> 4).astype(int),
                            bank[t+"_action"].astype(int)) for t in tags]
            diagnostics = np.mean(runs, axis=0)[:len(METRICS)]
            np.testing.assert_allclose(diagnostics[4], success)
            controls[label] = dict(zip(METRICS, diagnostics, strict=True))
    return controls


def summarize(root, names):
    archive = Path(os.environ.get("PUSHT_ARCHIVE_REPO", "."))
    held = Path(os.environ.get("UNIFIED_FETCH_TEST", archive / "runs/fetch_critic_20261219/actions.npz"))
    training = archive / "build/fetch_pairing/rack/pickup.npz"
    base.check(base.digest(held) == TEST and base.digest(training) == TRAIN, "Changed bank or planner")
    bank = base.arrays(held)
    x, y = bank["x"], bank["y"]
    base.check(x.shape == (8192, 16) and y.shape == (8192, 64), "Unexpected bank dimensions")
    with np.load(training, allow_pickle=False) as train:
        model = train["t"][..., 0]
    controls = archived(bank, model)
    base.check(len(names) == len(set(names)) and not set(names).intersection([REFERENCE, *controls]),
               "Methods need unique names")
    receipt = tuned.lock(tuned.ROOT, tuned.ORIGINAL)
    sources = base.read(tuned.ROOT / "selection.json")["sources"]["fetch"]
    fits, values, seed_results = {}, {}, {}
    for name in [REFERENCE, *names]:
        runs = []
        fits[name], seed_results[name] = {}, {}
        for seed in base.SEEDS:
            if name == REFERENCE:
                meta, rows = tuned.verified(tuned.ROOT, "fetch/pickup", seed, receipt, sources)
            else:
                meta, rows = load_fit(root, name, seed)
            scores = validate(rows, x, y, model)
            runs.append(scores)
            seed_results[name][str(seed)] = dict(zip(METRICS, scores.mean(1).tolist(), strict=True))
            fits[name][str(seed)] = {k: meta[k] for k in (
                "seed", "job", "policy", "records", "seconds", "forecasts", "visits",
                "decisions", "parameters", "peak_rss_kb", "config", "sources") if k in meta}
        values[name] = dict(zip(METRICS, np.mean(runs, axis=0), strict=True))
    values.update(controls)

    draws = np.random.default_rng(base.BOOT).integers(64, size=(base.DRAWS, 64))

    def interval(v):
        lo, hi = np.percentile(v[draws].mean(1), [2.5, 97.5])
        return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi))

    metrics = {k: {m: interval(v) for m, v in scores.items()} for k, scores in values.items()}
    comparisons = {}
    for name in names:
        comparisons[name] = {}
        for label, scores in values.items():
            if label == name:
                continue
            delta = {m: interval(values[name][m] - v) for m, v in scores.items()}
            d = delta["success"]
            result = "better" if d["lo"] > 0 else "worse" if d["hi"] < 0 else "inconclusive"
            comparisons[name][label] = dict(delta=delta, result=result)
    return dict(complete=True, units=64, inventories_per_unit=128, seeds=list(base.SEEDS),
                bootstrap_seed=base.BOOT, draws=base.DRAWS, test=TEST, train=TRAIN,
                selection=receipt["selection"], fits=fits, by_seed=seed_results, metrics=metrics,
                comparisons=comparisons, fixtures={k: {m: v.tolist() for m, v in scores.items()}
                                                   for k, scores in values.items()})


def markdown(report):
    lines = ["# Sampled values on modified FetchSlide", "",
             "Exploratory replay on 64 previously inspected physical setups with 128 inventories each. "
             "We verified the greedy commands against the frozen planner and their outcomes against "
             "the simulator archive. No new physical outcomes were collected for this comparison.", "",
             "Each rate averages inventories and available fixed fits within a setup. "
             f"We resample the 64 setups jointly {report['draws']:,} times with seed {report['bootstrap_seed']}. "
             "Intervals are pointwise and conditional on the fits. They exclude uncertainty from model selection "
             "and multiple comparisons.", "",
             "## What survives in two slots?", "",
             "All rates are over every inventory, in percent. A viable pair would succeed if both retained "
             "pucks were loaded. Missing either role counts as a nonviable pair. The planner can choose "
             "any of the 64 loads, so actual success can differ from pair viability.", "",
             "| Method | Both roles | Viable pair | Loaded retained pair | Tied maximum | Success [95% CI] |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, scores in report["metrics"].items():
        if "viable_pair" in scores:
            rates = " | ".join(base.fmt("success", scores[m]["mean"]) for m in METRICS[:-1])
            lines.append(f"| {label} | {rates} | {base.interval('success', scores['success'])} |")
    lines += ["", "## Paired success comparisons", "",
              "Differences subtract the comparator from the named policy in percentage points. "
              "All methods use the same evaluation inventories. Training data access, representation, "
              "compute and initialization can differ. Fitted tables enumerate feasible pairs. The peak "
              "and coverage rules use task knowledge. Full history exceeds the two-slot budget."]
    for name, comparisons in report["comparisons"].items():
        lines += ["", f"### {name}", "", "| Comparator | Success (%) | Difference [95% CI] | Result |",
                  "|---|---:|---:|---|"]
        for label, row in comparisons.items():
            rate = report["metrics"][label]["success"]["mean"]
            delta = base.interval("success", row["delta"]["success"], signed=True)
            lines.append(f"| {label} | {100*rate:.2f} | {delta} | {row['result']} |")
    lines += ["", "## Training work and individual fits", "",
              "Counts are per fit. Elapsed training time excludes queue time. The tuned policy's "
              "original logs did not record peak resident memory.", "",
              "| Method | Seed | Success (%) | Parameters | Decisions | Requests | Forecasts | Seconds | Peak RSS (MiB) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, fits in report["fits"].items():
        for seed, meta in fits.items():
            peak = f"{meta['peak_rss_kb']/1024:.1f}" if meta.get("peak_rss_kb") else "—"
            success = report["by_seed"][name][seed]["success"]
            lines.append(f"| {name} | {seed} | {100*success:.2f} | {meta['parameters']:,} | "
                         f"{meta['decisions']:,} | {meta['visits']:,} | {meta['forecasts']:,} | "
                         f"{meta['seconds']:.1f} | {peak} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    base.check(args.root.resolve() not in (tuned.ROOT.resolve(), tuned.ORIGINAL.resolve()),
               "Preserve the reference reports")
    result = summarize(args.root, args.names)
    outputs = {"summary.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
               "results.md": markdown(result)}
    for filename, body in outputs.items():
        target = args.root / filename
        temp = target.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(body)
        temp.replace(target)
        print("Saved", target)
    print(outputs["results.md"])


if __name__ == "__main__":
    main()
