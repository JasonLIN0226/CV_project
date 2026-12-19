"""Cluster paired coadaptation comparisons by physical family."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty

KEYS = ["own", "common", "masked", "random", "fifo", "cue", "cue_sibling",
        "hindsight", "hit", "common_penalty", "cue_penalty", "own_penalty", "stochastic"]
ARMS = ["C0", "C1", "C2", "adapter_only"]


def matrices(scores, idx, clock):
    return {label: {key: np.stack([s[key] for s in rows[clock]])[:, idx].mean(-1)
                    for key in rows[clock][0]} for label, rows in scores.items()}


def summarize(matrix, draws):
    means = {label: {k: x.mean() for k, x in scores.items()} for label, scores in matrix.items()}
    mean_seeds = {label: {k: x.mean(1).tolist() for k, x in scores.items()} for label, scores in matrix.items()}
    comparisons = {}
    for label in matrix:
        for before, after in [("cue", "masked"), ("own", "masked"), ("cue", "cue_sibling"),
                              ("common", "common_sibling"), ("own", "own_sibling"), ("hindsight", "masked")]:
            comparisons[f"{label}.{before} minus {after}"] = paired(matrix[label][before] - matrix[label][after], draws)
    if "C2_3" in matrix:
        for a, b in [("C2_3", "C1_3"), ("C1_3", "C0_3"), ("C2_3", "C0_3"),
                     ("C2_3", "adapter_only_3"), ("C0_3", "A4"), ("adapter_only_3", "A4")]:
            for key in KEYS:
                comparisons[f"{a} minus {b}.{key}"] = paired(matrix[a][key] - matrix[b][key], draws)
    return dict(means=means, seeds=mean_seeds, comparisons=comparisons)


def run(root):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    summary = {}
    lines = ["# Frozen-reader diagnostics and coadaptation", "",
             "[Protocol](coadaptation.md) · [Paired family intervals and seed-specific scores](round_summary.json)", "",
             "All results use the same 32 development families, three siblings and three fixed seed pairs. MSE averages both horizons across all standardized feature coordinates. Cue and hindsight results use privileged information solely in a separate evaluation process. A hit means the learned policy kept at least one annotated cue frame.", ""]
    for version in ("v5b", "v5c"):
        path = root / version
        a = json.loads((path / "diagnostic.json").read_text())
        c = json.loads((path / "round_scores.json").read_text())
        if a["families"] != c["families"] or a["alignment"] != c["alignment"]:
            raise ValueError("A and C stratum definitions differ")
        alignment = a["alignment"]
        groups = a["families"]
        idx = np.stack([np.flatnonzero(np.array(groups) == f) for f in sorted(set(groups))])
        if idx.shape != (32, 3):
            raise ValueError("Family grouping failed")
        summary[version] = dict(alignment=alignment)
        lines.extend(["## " + version, "",
                      f"The input projection preserves {100*alignment['observation_fraction']:.2f}% of the squared differences between siblings' standardized marked observations before whitening. The output subspace preserves {100*alignment['output_fraction']:.2f}% of sibling target variation. Within-family target variation alone imposes MSE of {alignment['irreducible_recent']:.5f} for a common forecast and {alignment['output_floor']:.5f} for a reader restricted to the output subspace even with ideal history. Both bounds condition on the observed source families and uniformly weighted siblings.", ""])
        for clock in ["terminal", "control"]:
            matrix = matrices({**a["scores"], **c["scores"]}, idx, clock)
            if not np.allclose(matrix["C0_3"]["common"], matrix["A4"]["own"], atol=5e-5):
                raise ValueError("C0 common reader changed")
            if not np.allclose(matrix["C2_1"]["common"], matrix["adapter_only_1"]["common"], atol=5e-5):
                raise ValueError("First C2 update differs from adapter-only control")
            item = summarize(matrix, draws)
            summary[version][clock] = item
            lines.extend(["### " + clock.title(), "",
                          "| Arm | Own | Common | Masked | Random | FIFO | Cue | Wrong sibling cue | Best pair in hindsight | Cue hit |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for label in ["A4", "A6_restricted"] + [arm+"_3" for arm in ARMS]:
                values = item["means"][label]
                lines.append("| "+label+" | "+" | ".join(f"{values[k]:.6f}" for k in KEYS[:9])+" |")
            lines.extend(["", "| Paired contrast | Mean [95% interval] |", "|---|---:|"])
            for key in ["C2_3 minus C1_3.own", "C2_3 minus C1_3.common", "C2_3 minus C1_3.common_penalty",
                        "C2_3 minus C1_3.cue_penalty", "C1_3 minus C0_3.own", "C2_3 minus C0_3.own",
                        "C2_3 minus adapter_only_3.own", "A4.cue minus masked", "A4.cue minus cue_sibling",
                        "A6_restricted.cue minus masked", "A6_restricted.cue minus cue_sibling",
                        "C2_3.cue minus masked", "C2_3.cue minus cue_sibling"]:
                lines.append(f"| {key} | {uncertainty(item['comparisons'][key])} |")
            lines.append("")
        timing = [json.loads((path / f"rounds_{seed}.json").read_text()) for seed in (17, 29, 43)]
        lines.extend(["### Training costs per seed", "", "| Arm | Reader updates | Selector updates | Recomputed pair forecasts | Median seconds |", "|---|---:|---:|---:|---:|"])
        for arm in ARMS:
            metrics = [s["metrics"][arm] for s in timing]
            duration = [sum(sum(z.get(k, {}).get("seconds", 0) for k in ("reader", "actor", "table")) for z in m) for m in metrics]
            ru = sum(r.get("reader", {}).get("updates", 0) for r in metrics[0])
            su = sum(r.get("actor", {}).get("updates", 0) for r in metrics[0])
            calls = sum(r.get("table", {}).get("adapter_calls", 0) for r in metrics[0])
            lines.append(f"| {arm} | {ru:,} | {su:,} | {calls:,} | {np.median(duration):.2f} |")
        lines.extend(["", "The per-seed logs retain every round and hardware, runtime, input and checkpoint provenance. The control uses the same planned-action length at the earlier query. Deployment uses greedy retention. The machine-readable report also contains exact stochastic risk.", ""])
    (root / "round_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (root / "round_results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
