"""Paired development estimates for fixed-survivor initialization on A6."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty
from scripts.aggregate_results.acquisition_pusht_transfer import CLOCKS, SEEDS, SELECTORS, SIMPLE, VERSIONS

ACTORS = ["cold", "warm", "refined"]
DISPLAY = {"cold": "Cold DP", "warm": "Fixed-survivor start", "refined": "Warm DP",
           "A0": "Recent only", "A6": "Full history", "diversity": "Max-distance"}
CONTRASTS = [("refined", "cold"), ("refined", "warm"), ("warm", "cold"), ("cold", "archived")]
CONTRASTS += [(k, r) for k in ACTORS for r in SIMPLE + ["A0", "A6", "masked", k+"_swap", k+"_stochastic"]]


def dataset(folder, draws):
    packs = [json.loads((folder / f"warm_{seed}.json").read_text()) for seed in SEEDS]
    fits = [p["fit"] for p in packs]
    if [f["seed"] for f in fits] != SEEDS or any(f["version"] != folder.name for f in fits):
        raise ValueError("Incorrect reader or variant")
    for key in ("warm", "refined"):
        if [f[key]["seed"] for f in fits] != SELECTORS:
            raise ValueError("Unexpected paired seed")
    if any(f["code"] != fits[0]["code"] for f in fits) or len({p["validation_sha256"] for p in packs}) != 1:
        raise ValueError("Code or development inputs changed")
    groups = np.asarray(packs[0]["families"])
    ids = np.stack([np.flatnonzero(groups == group) for group in sorted(set(groups))])
    if ids.shape != (32, 3) or any(p["families"] != groups.tolist() for p in packs):
        raise ValueError("Misaligned physical families")
    result = dict(fits=fits)
    for clock in CLOCKS:
        block = dict(cold_path_changes=[p[clock]["cold_path_changes"] for p in packs],
                     max_decode_error=max(p[clock]["max_decode_error"] for p in packs))
        for metric in ("mse", "raw_mse"):
            matrix, horizons = {}, {}
            for arm in packs[0][clock][metric]:
                x = np.stack([p[clock][metric][arm] for p in packs])
                if x.shape != (3, 96, 2) or not np.isfinite(x).all():
                    raise ValueError("Invalid scores")
                matrix[arm] = x[:, ids].mean(axis=(2, 3))
                horizons[arm] = x.mean(axis=(0, 1)).tolist()
            block[metric] = dict(means={k: float(v.mean()) for k, v in matrix.items()}, horizons=horizons,
                                 by_seed={k: v.mean(axis=1).tolist() for k, v in matrix.items()},
                                 paired={a+" vs "+b: paired(matrix[a]-matrix[b], draws) for a, b in CONTRASTS})
        result[clock] = block
    return result


def main(out):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    data = {v: dataset(out / v, draws) for v in VERSIONS}
    lines = ["# Does fixed-survivor initialization transfer to the frozen A6 reader?", "",
             "[Protocol](protocol.md) · [Raw and standardized scores, horizons, seed means and all contrasts](summary.json)",
             "", "Development only. Lower standardized +6/+12 MSE is better. The earlier control is twenty frames before the final query. Each comparison uses the same frozen reader and two historical slots except the recent-only and full-history references. The warm policy receives extra supervised updates.", "",
             "| Policy | Clean | Distractors | Clean control | Distractor control |", "|---|---:|---:|---:|---:|"]
    cells = [data[v][c]["mse"] for c in CLOCKS for v in VERSIONS]
    for arm in ACTORS + SIMPLE + ["masked", "refined_swap", "A0", "A6"]:
        lines.append("| "+DISPLAY.get(arm, arm)+" | "+" | ".join(f"{x['means'][arm]:.6f}" for x in cells)+" |")
    lines.extend(["", "Differences subtract the second policy. A negative interval favors the first. The 95% intervals resample 32 physical families, conditional on three fixed seed pairs. Contrasts are exploratory and unadjusted.", "",
                  "| Difference | Clean | Distractors | Clean control | Distractor control |", "|---|---:|---:|---:|---:|"])
    for a, b in CONTRASTS:
        if a == "refined" or (a, b) in (("warm", "cold"), ("cold", "archived")):
            lines.append("| "+DISPLAY.get(a, a)+" minus "+DISPLAY.get(b, b)+" | "+" | ".join(
                uncertainty(x["paired"][a+" vs "+b]) for x in cells)+" |")
    for v in VERSIONS:
        x = data[v]["terminal"]["mse"]["paired"]
        changed = sum(sum(data[v][c]["cold_path_changes"]) for c in CLOCKS)
        lines.extend(["", f"**{v}**. The reloaded cold checkpoint changed {changed} of 576 greedy pairs across both queries."])
        for k, label in (("cold", "the cold start"), ("warm", "the supervised start")):
            p = x["refined vs "+k]
            verdict = "lower than" if p["hi"] < 0 else "higher than" if p["lo"] > 0 else "inconclusive against"
            lines.append(f"Warm DP terminal MSE was {verdict} {label}.")
    (out / "summary.json").write_text(json.dumps(data, allow_nan=False, indent=2)+"\n")
    (out / "results.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
