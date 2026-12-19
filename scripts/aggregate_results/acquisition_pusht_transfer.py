"""Paired family effects for the frozen A6 two-slot transfer."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty

SEEDS = [17, 29, 43]
SELECTORS = [113, 127, 149]
VERSIONS = ["v5b", "v5c"]
CLOCKS = ["terminal", "control"]
SIMPLE = ["reservoir", "fifo", "first", "spread", "diversity"]
ARMS = ["A0", "A-empty", "A4", "A6", "common", "own", "stochastic"] + SIMPLE + [
    "masked", "own_swap", "common_swap", "fifo_swap", "first_swap", "spread_swap", "diversity_swap"]
TESTS = [("own", x) for x in ["common", "A0", "A-empty", "A4", "A6", "stochastic"] + SIMPLE + ["masked", "own_swap"]]
TESTS += [("common", x) for x in ["masked", "common_swap", "A4", "A0"]] + [
    (rule, ref) for rule in SIMPLE[1:] for ref in ("masked", rule+"_swap")]
DISPLAY = dict(own="Refitted DP", common="Original A4 policy", stochastic="Refitted stochastic",
               masked="Masked", own_swap="Refitted, swapped", common_swap="Original policy, swapped",
               reservoir="Uniform reservoir", fifo="FIFO", first="First two", spread="First and latest",
               diversity="Max-distance", A0="A0 recent", A4="A4 original system", A6="A6 full reference")


def summary(packs, ids, clock, metric, draws):
    matrix, horizons = {}, {}
    for arm in ARMS:
        scores = np.stack([p[clock][metric][arm] for p in packs])
        if scores.shape != (3, 96, 2) or not np.isfinite(scores).all():
            raise ValueError("Unexpected error shape")
        matrix[arm] = scores[:, ids].mean(axis=(2, 3))
        horizons[arm] = scores.mean(axis=(0, 1)).tolist()
    contrasts = {k+" vs "+r: paired(matrix[k]-matrix[r], draws) for k, r in TESTS}
    return dict(means={k: x.mean() for k, x in matrix.items()}, paired=contrasts, horizons=horizons,
                by_seed={k: x.mean(1).tolist() for k, x in matrix.items()},
                best_simple=min(SIMPLE, key=lambda k: matrix[k].mean()),
                beats_all_simple=all(contrasts["own vs "+k]["hi"] < 0 for k in SIMPLE),
                improves_vs_common=bool(contrasts["own vs common"]["hi"] < 0),
                content_check=all(contrasts["own vs "+k]["hi"] < 0 for k in ("masked", "own_swap")))


def dataset(folder, draws):
    packs = [json.loads((folder / f"transfer_{s}.json").read_text()) for s in SEEDS]
    fits = [x["fit"] for x in packs]
    if [x["seed"] for x in fits] != SEEDS or [x["selector"]["seed"] for x in fits] != SELECTORS:
        raise ValueError("Changed seeds")
    for key in ("source", "core", "readout", "train_sha256", "bases_sha256"):
        if len({x[key] for x in fits}) != 1:
            raise ValueError("Data or code changed")
    groups = np.asarray(packs[0]["families"])
    ids = np.stack([np.flatnonzero(groups == g) for g in sorted(set(groups))])
    if ids.shape != (32, 3) or any(p["families"] != groups.tolist() for p in packs):
        raise ValueError("Development family alignment failed")
    s = {c: {m: summary(packs, ids, c, m, draws) for m in ("mse", "raw_mse")} for c in CLOCKS}
    s["fits"] = fits
    s["max_decode_error"] = max(x[c]["max_decode_error"] for x in packs for c in CLOCKS)
    s["batch_latency_ms"] = [x["terminal"]["batch_latency_ms"] for x in packs]
    return s


def run(root):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    data = {v: dataset(root / v, draws) for v in VERSIONS}
    results = dict(datasets=data, resamples=len(draws), reader_seeds=SEEDS, selector_seeds=SELECTORS)
    lines = ["# Dense reader, two retained observations", "",
             "[Development protocol](protocol.md) · [All contrasts, horizons, seeds and costs](summary.json) · [Reader pretraining](../acquisition_pusht_20261212/results.md)", "",
             "Lower MSE is better. The original A4 policy and refitted DP use the same frozen A6 reader with two slots. A4 original system uses its own sparse-trained reader. Only A6 full reference sees all eligible history at evaluation. The control query occurs twenty frames earlier. All forecast errors average +6 and +12 across all standardized coordinates.", "",
             "## Primary comparison", ""]
    for v in VERSIONS:
        item = data[v]["terminal"]["mse"]
        result = item["paired"]["own vs common"]
        action = "improved" if result["hi"] < 0 else ("worsened" if result["lo"] > 0 else "was inconclusive")
        text = "lower than all five simple rules" if item["beats_all_simple"] else "no established advantage over all simple rules"
        use = "both content checks passed" if item["content_check"] else "content-use criterion unmet"
        lines.append(f"- {v} refitting {action}, {uncertainty(result)}. The comparison showed {text}. The observed best simple rule was {DISPLAY[item['best_simple']]}. The two-slot readout had {use}.")
    lines.extend(["", "## Prediction errors", "",
                  "| Method | Clean | Distractors | Clean control | Distractor control |", "|---|---:|---:|---:|---:|"])
    for k in ARMS:
        values = [data[v][c]["mse"]["means"][k] for c in CLOCKS for v in VERSIONS]
        lines.append("| " + DISPLAY.get(k, k) + " | " + " | ".join(f"{x:.6f}" for x in values) + " |")
    for c in CLOCKS:
        lines.extend(["", "## " + c.title() + " paired effects", "",
                      "| First minus second | Clean [95% interval] | Distractors [95% interval] |", "|---|---:|---:|"])
        for a, b in TESTS:
            cells = [uncertainty(data[v][c]["mse"]["paired"][a+" vs "+b]) for v in VERSIONS]
            lines.append("| " + DISPLAY.get(a, a) + " − " + DISPLAY.get(b, b) + " | " + " | ".join(cells) + " |")
    lines.extend(["", "## Incremental fitting and deployment costs", "",
                  "The initial A6 training used dense histories. Each new selector update reuses the frozen pair table. Two slots occupy 1,056 additional persistent bytes. Latency is measured per padded batch of 96 episodes, excluding feature extraction and final target projection. No simulator interactions occurred.", "",
                  "| Variant | Reader / selector | Hardware | Pair forecasts | Recent calls | Selector updates | Table s | Fit s | Selector ms | Readout ms |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for v in VERSIONS:
        for f, latency in zip(data[v]["fits"], data[v]["batch_latency_ms"]):
            t, a = f["costs"], f["selector"]
            lines.append(f"| {v} | {f['seed']} / {a['seed']} | {f['gpu']} | {t['adapter_calls']:,} | {t['reader_calls']:,} | {a['updates']:,} | {t['seconds']:.3f} | {a['seconds']:.2f} | {latency['selector']:.3f} | {latency['reader']:.3f} |")
    lines.extend(["", "Intervals use 20,000 bootstrap draws of 32 development families with siblings and three paired seeds held together. They are conditional on fitted seeds and fixed swaps, with no multiple-comparison adjustment. The two variants share physical families. These exploratory findings concern forecast error on recorded trajectories. They do not establish control success or independent generalization."])
    (root / "summary.json").write_text(json.dumps(results, allow_nan=False, indent=2)+"\n")
    (root / "results.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
