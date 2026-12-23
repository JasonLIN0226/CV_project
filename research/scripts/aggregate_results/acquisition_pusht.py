"""Paired family estimates for annotation-free PushT development."""
import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ["A0", "A-empty", "A1", "A2", "A3", "first", "spread", "diversity",
        "A4", "A4_stochastic", "A6", "masked", "A2_swap", "A3_swap", "A4_swap",
        "A6_masked", "A6_swap"]
SIMPLE = ["A2", "A3", "first", "spread", "diversity"]
PAIRS = [("A-empty", "A0"), ("A1", "A0")] + [
    (arm, ref) for arm in ["A2", "A3", "A4", "A6"]
    for ref in ["A0", "A-empty", "A6_masked" if arm == "A6" else "masked", arm+"_swap"]
] + [("A4", ref) for ref in SIMPLE + ["A4_stochastic", "A6"]]


def paired(diffs, draws):
    values = diffs.mean(axis=0)
    lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(diff=values.mean(), lo=lo, hi=hi, seed_diff=diffs.mean(axis=1).tolist())


def results(packs, point, metric, draws):
    groups = np.asarray(packs[0]["families"])
    ids = np.stack([np.flatnonzero(groups == f) for f in sorted(set(groups))])
    if ids.shape != (32, 3) or any(pack["families"] != groups.tolist() for pack in packs):
        raise ValueError("Unexpected family alignment")
    means, horizons = {}, {}
    for arm in ARMS:
        a = np.stack([pack[point][metric][arm] for pack in packs])
        if not np.isfinite(a).all() or a.shape[1:] != (96, 2):
            raise ValueError("Unexpected score shape")
        horizons[arm] = a.mean(axis=(0, 1)).tolist()
        means[arm] = a[:, ids].mean(axis=(2, 3))
    return dict(means={k: v.mean() for k, v in means.items()}, horizons=horizons,
                by_seed={k: v.mean(axis=1).tolist() for k, v in means.items()},
                best_simple=min(SIMPLE, key=lambda k: means[k].mean()),
                paired={arm+" vs "+ref: paired(means[arm] - means[ref], draws) for arm, ref in PAIRS})


def uncertainty(x):
    return f"{x['diff']:+.6f} [{x['lo']:+.6f}, {x['hi']:+.6f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    report = dict(seeds=[17, 29, 43], selector_seeds=[113, 127, 149], resamples=len(draws), datasets={})
    for v in ["v5b", "v5c"]:
        path = args.out / v
        packs = [json.loads((path / f"reader_{s}.json").read_text()) for s in report["seeds"]]
        if [p["train"]["seed"] for p in packs] != report["seeds"]:
            raise ValueError("Reader seeds changed")
        if [p["train"]["A4"]["seed"] for p in packs] != report["selector_seeds"]:
            raise ValueError("Selector seeds changed")
        if len({p["train"]["inputs"] for p in packs}) != 1 or len({p["train"]["source_sha256"] for p in packs}) != 1:
            raise ValueError("Inputs or software differ between seeds")
        summary = {p: {m: results(packs, p, m, draws) for m in ["mse", "raw_mse"]} for p in ["terminal", "control"]}
        summary["control_max_sibling_diff"] = json.loads((path / "inputs.json").read_text())["control_max_sibling_diff"]
        summary["max_decode_error"] = max(p[k]["table_error"] for p in packs for k in ("terminal", "control"))
        summary["device"] = [p["train"]["gpu"] for p in packs]
        summary["fit_jobs"] = [p["train"]["fit_job"] for p in packs]
        summary["slots_bytes"] = 2 * packs[0]["bytes_per_slot"]
        summary["max_full_history_bytes"] = packs[0]["bytes_per_slot"] * (max(packs[0]["terminal"]["clocks"]) - 3)
        summary["batch_latency_ms"] = {arm: np.median([p["terminal"]["batch_latency_ms"][arm] for p in packs])
                                       for arm in packs[0]["terminal"]["batch_latency_ms"]}
        summary["training"] = {
            key: {**{k: v for k, v in packs[0]["train"][key].items() if k not in ("mse", "seed", "seconds")},
                  "seconds": [p["train"][key]["seconds"] for p in packs]}
            for key in ["A0", "empty", "diverse", "full", "costs", "A4"]}
        report["datasets"][v] = summary

    lines = ["# Annotation-free PushT development results", "",
             "Scores average +6 and +12 observation-space I-JEPA feature MSE across 96 episodes and three reader–selector pairs. The table uses the original standardized 5,120 coordinates. Lower is better. The control query occurs 20 frames earlier. Both variants reuse development families. [Design and hypotheses](protocol.md) · [Intervals, separate horizons, seed means and raw errors](summary.json)", "",
             "| Arm | Clean | Distractors | Clean control | Distractor control |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        values = [report["datasets"][v][p]["mse"]["means"][arm] for p in ["terminal", "control"] for v in ["v5b", "v5c"]]
        lines.append("| "+arm+" | "+" | ".join(f"{a:.6f}" for a in values)+" |")
    lines.extend(["", "## Paired differences", "",
                  "Each row subtracts the second method from the first. Negative differences favor the first method. Intervals use 20,000 paired family bootstrap draws conditional on the three fixed seed pairs. They are exploratory and unadjusted for multiple contrasts.",
                  "", "| Contrast | Clean terminal MSE [95% interval] | Distractor terminal MSE [95% interval] |",
                  "|---|---:|---:|"])
    for arm, ref in PAIRS:
        lines.append("| "+arm+" minus "+ref+" | "+" | ".join(
            uncertainty(report["datasets"][v]["terminal"]["mse"]["paired"][arm+" vs "+ref]) for v in ["v5b", "v5c"]) + " |")
    for v in ["v5b", "v5c"]:
        info = report["datasets"][v]
        lines.extend(["", "## "+v+" costs and checks", "",
                      f"Jobs {', '.join(info['fit_jobs'])}. Devices {', '.join(info['device'])}. Two history slots use {info['slots_bytes']} bytes, and full history uses at most {info['max_full_history_bytes']} bytes, excluding the shared recent window and weights. No simulator interactions. Largest absolute mismatch between pair-table and reconstructed MSE was {info['max_decode_error']:.3g}. The maximum within-family control target differences at the two horizons were {info['control_max_sibling_diff']}.", "",
                      "| Stage | Trainable parameters | Updates | Predictions | Median seconds |",
                      "|---|---:|---:|---:|---:|"])
        for stage, costs in info["training"].items():
            calls = (costs.get("predictions", 0) + costs.get("frozen_base_predictions", 0)
                     + costs.get("base_calls", 0) + costs.get("adapter_calls", 0))
            lines.append(f"| {stage} | {costs.get('trainable', 0):,} | {costs.get('updates', 0):,} | {calls:,} | {np.median(costs['seconds']):.2f} |")
        lines.extend(["", "Median synchronized milliseconds per padded batch of 96 development episodes, excluding feature extraction and final coefficient decoding. A4 uses the A3 readout after running its selector over the complete stream. Selection and prediction times are separate.", "",
                      "| Stage | Milliseconds |", "|---|---:|"])
        for key, value in info["batch_latency_ms"].items():
            lines.append(f"| {key} | {value:.3f} |")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "results.md").write_text("\n".join(lines) + "\n")
    print("Aggregated development families")


if __name__ == "__main__":
    main()
