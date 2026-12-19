"""Physical-family resampling for extra PushT development arms."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty

SEEDS = [17, 29, 43]
SELECTOR = [113, 127, 149]
VERSIONS = ["v5b", "v5c"]
ARMS = ["A5", "joint_adapter", "A7"]
CLOCKS = ["terminal", "control"]
SIMPLE = ["fifo", "reservoir", "first", "spread", "diversity"]
CONTROLS = SIMPLE + ["masked", "swap", "common", "stochastic"]


def summarize(raw, matrix, groups, draws):
    idx = np.stack([np.flatnonzero(groups == f) for f in sorted(set(groups))])
    if idx.shape != (32, 3):
        raise ValueError("Unexpected family count")
    means, horizons = {}, {}
    for label, x in matrix.items():
        if x.shape not in [(3, 96, 2), (3, 96)] or not np.isfinite(x).all():
            raise ValueError(label)
        if x.ndim == 3:
            horizons[label] = x.mean(axis=(0, 1)).tolist()
            x = x.mean(axis=-1)
        means[label] = x[:, idx].mean(-1)
    tests = [("A5", "A5.empty"), ("A5.common", "A4"), ("A7", "joint_empty"),
             ("A7", "joint_adapter"), ("A7.common", "joint_adapter.common")]
    if not raw:
        tests += [("joint_adapter", "C0"), ("joint_adapter.common", "A4"),
                  ("A7", "C2"), ("A7", "C0")]
    for arm in ARMS:
        tests += [(arm, ref) for ref in ["A0", "A-empty", "A4", "A6"] + [arm+"."+k for k in CONTROLS]]
    return dict(means={k: v.mean() for k, v in means.items()},
                by_seed={k: v.mean(axis=1).tolist() for k, v in means.items()},
                best_simple={arm: min(SIMPLE, key=lambda k: means[arm+"."+k].mean()) for arm in ARMS},
                horizons=horizons, paired={a+" vs "+b: paired(means[a]-means[b], draws) for a, b in tests})


def matrix(extra, core, rounds, clock, metric):
    x = {key: np.stack([p[clock][metric][key] for p in core]) for key in ("A0", "A-empty", "A4", "A6")}
    if metric == "mse":
        for arm in ("C0", "C2"):
            x[arm] = np.stack([v["own"] for v in rounds["scores"][arm+"_3"][clock]])
    for arm in ARMS + ["joint_empty"]:
        values = [p["arms"][arm][clock][metric] for p in extra]
        main = "masked" if arm == "joint_empty" else "own"
        for k in values[0]:
            x[arm if k == main else arm+"."+k] = np.stack([row[k] for row in values])
    return x


def costs(packs):
    out = {}
    for arm in ARMS + ["joint_empty"]:
        stages = [p["arms"][arm]["training"] for p in packs]
        entry = {}
        for key in (["empty", "shared", "costs", "selector"] if arm == "A5" else ["joint"]):
            runs = [s[key] if key != "joint" else s for s in stages]
            row = runs[0]
            entry[key] = dict(seconds=[v["seconds"] for v in runs],
                              parameters=row.get("trainable", 0), updates=row.get("updates", 0),
                              base_calls=row.get("reader_calls", row.get("frozen_base_predictions", 0)),
                              feasible_calls=row.get("feasible", row.get("adapter_calls", row.get("predictions", 0))),
                              padded_calls=row.get("padded_adapter_calls", row.get("adapter_calls", row.get("predictions", 0))))
        out[arm] = entry
    return out


def dataset(path, draws):
    extra = [json.loads((path / f"additional_{s}.json").read_text()) for s in SEEDS]
    core = [json.loads((path / f"reader_{s}.json").read_text()) for s in SEEDS]
    rounds = json.loads((path / "round_scores.json").read_text())
    groups = rounds["families"]
    for seed, sel, x, a in zip(SEEDS, SELECTOR, extra, core):
        if groups != x["families"] or groups != a["families"]:
            raise ValueError("Episode order changed")
        if seed != x["seed"] or sel != x["selector"] or a["train"]["checkpoint_sha256"] != x["origin"]:
            raise ValueError("Different initialization")
        if a["train"]["inputs"] != x["training"] or a["train"]["source_sha256"] != x["core"]:
            raise ValueError("Core implementation or data changed")
        if x["script"] != extra[0]["script"]:
            raise ValueError("Multiple extra implementations")
        for arm in ARMS:
            for clock in CLOCKS:
                if x["arms"][arm][clock]["kept"]["common"] != a[clock]["kept"]["A4"]:
                    raise ValueError("Common histories changed")
    results = {c: {m: summarize(m == "raw_mse", matrix(extra, core, rounds, c, m), np.asarray(groups), draws)
                   for m in ("mse", "raw_mse")} for c in CLOCKS}
    timing = {arm: [x["arms"][arm]["terminal"]["batch_latency_ms"] for x in extra] for arm in ARMS + ["joint_empty"]}
    hardware = [x["gpu"] for x in extra]
    jobs = {arm: [x["arms"][arm]["fit_job"] for x in extra] for arm in ARMS + ["joint_empty"]}
    peak = max(x["arms"][arm][c]["max_decode_error"] for c in CLOCKS for arm in ARMS for x in extra)
    results.update(training=costs(extra), batch_latency_ms=timing, devices=hardware, jobs=jobs, max_decode_error=peak)
    return results


def run(root):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    report = dict(seeds=SEEDS, selectors=SELECTOR, datasets={v: dataset(root / v, draws) for v in VERSIONS},
                  family_resamples=len(draws))
    results = report["datasets"]
    lines = ["# Cross-attention and joint training on PushT", "",
             "[Development design](additional_arms.md) · [Seed estimates, horizon means, raw error and all contrasts](additional_summary.json)", "",
             "Standardized +6 and +12 full-coordinate MSE on 32 development families per variant, averaged over siblings and three prespecified reader–selector seed pairs. All arms deploy greedily except rows labeled stochastic or reservoir. The latter two average exactly over their distributions. The control query precedes the terminal query by 20 frames.", "",
             "| Policy | Clean | Distractors | Clean control | Distractor control |", "|---|---:|---:|---:|---:|"]
    for k in results["v5b"]["terminal"]["mse"]["means"]:
        row = [results[v][c]["mse"]["means"][k] for c in CLOCKS for v in VERSIONS]
        lines.append("| " + k + " | " + " | ".join(f"{x:.6f}" for x in row) + " |")
    lines.extend(["", "## Terminal contrasts", "",
                  "Negative values favor the first method. Paired intervals use 20,000 physical-family bootstrap draws conditional on the seeds and fixed swaps. Exploration uses many contrasts without multiplicity correction. Joint updates cost more pair predictions than the frozen reference. C2 also differs in the supervision clocks.", "",
                  "| First minus second | Clean MSE [95% interval] | Distractor MSE [95% interval] |", "|---|---:|---:|"])
    for label in results["v5b"]["terminal"]["mse"]["paired"]:
        lines.append("| " + label + " | " + " | ".join(
            uncertainty(results[v]["terminal"]["mse"]["paired"][label]) for v in VERSIONS) + " |")
    for v in VERSIONS:
        r = results[v]
        lines.extend(["", "## " + v, "",
                      f"Hardware {', '.join(r['devices'])}. Maximum absolute difference between compact and directly decoded pair costs was {r['max_decode_error']:.3g}. Each arm uses 1,056 persistent bytes for two slots beyond the common recent window. No simulator calls.", "",
                      "Incremental training costs exclude A0 pretraining for A5 and the A4 initialization for joint arms. The padded column includes invalid padded pairs computed and discarded. Synchronized runtimes are medians across the three jobs.", "",
                      "| Stage | Parameters | Updates | Recent predictor | Feasible adapter calls | Padded calls | Seconds |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arm, stages in r["training"].items():
            for key, t in stages.items():
                lines.append(f"| {arm} {key} | {t['parameters']:,} | {t['updates']:,} | {t['base_calls']:,} | {t['feasible_calls']:,} | {t['padded_calls']:,} | {np.median(t['seconds']):.2f} |")
        lines.extend(["", "Median latency in milliseconds per batch of 96. Selection spans the stream. Prediction excludes the final projection into observation space. Compare hardware before interpreting runtime differences.", "",
                      "| Arm | Reader | Selector |", "|---|---:|---:|"])
        for arm, stats in r["batch_latency_ms"].items():
            reader = np.median([s["reader"] for s in stats])
            actor = np.median([s.get("selector", 0.) for s in stats])
            lines.append(f"| {arm} | {reader:.3f} | {actor:.3f} |")
    (root / "additional_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (root / "additional_results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
