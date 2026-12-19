"""Paired physical-family estimates for the privileged reader experiment."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty

AXES = (("ordinary", "paired"), ("random", "cue"), ("residual", "integrated"))
FACTORS = ("paired basis","explicit pair","integrated regime")
SEEDS = (17,29,43)
BITS = list(itertools.product([0,1],repeat=3))
NAMES = {bits: "_".join(axis[i] for i,axis in zip(bits,AXES)) for bits in BITS}
VERSIONS = ("v5b","v5c")
MODES = ("masked","correct","swapped","donor","fifo")


def contrasts(matrix, draws):
    result = {}
    for count in (1,2,3):
        for axes in itertools.combinations(range(3),count):
            effect = sum(math_sign(bits,axes)*matrix[bits] for bits in BITS)/(2**(3-count))
            result[" × ".join(FACTORS[i] for i in axes)] = paired(effect,draws)
    for i,name in enumerate(FACTORS):
        for bits in BITS:
            if bits[i]:
                continue
            other = tuple(1 if j==i else b for j,b in enumerate(bits))
            fixed = ", ".join(AXES[j][bits[j]] for j in range(3) if j!=i)
            result[f"{name} | {fixed}"] = paired(matrix[other]-matrix[bits],draws)
    return result


def math_sign(bits, axes):
    return (-1)**sum(1-bits[i] for i in axes)


def scores(data, idx, metric, draws):
    cells = {}
    diffs = {k:{} for k in MODES if k!="correct"}
    by_mode = {k:{} for k in MODES}
    for bits,name in NAMES.items():
        sets = [data["seeds"][str(s)]["arms"][name] for s in SEEDS]
        matrices = {}
        horizons = {}
        for k in MODES:
            a = np.stack([u[metric][k] for u in sets])
            if a.shape!=(3,96,2) or not np.isfinite(a).all():
                raise ValueError("Invalid forecast scores")
            matrices[k] = a[:,idx].mean((2,3))
            by_mode[k][bits] = matrices[k]
            horizons[k] = a.mean((0,1)).tolist()
        benefit = {}
        for key in diffs:
            delta = matrices[key]-matrices["correct"]
            diffs[key][bits] = delta
            benefit[key] = paired(delta,draws)
        cells[name] = dict(means={k:v.mean() for k,v in matrices.items()},
                           seeds={k:v.mean(1).tolist() for k,v in matrices.items()},
                           horizons=horizons, benefit=benefit,
                           nearest={k:np.mean([u["nearest"][k] for u in sets]) for k in MODES})
    return dict(cells=cells, gain_effects={k:contrasts(m,draws) for k,m in diffs.items()},
                direct_effects={k:contrasts(m,draws) for k,m in by_mode.items() if k in ("masked","correct")})


def summarize(folder, draws):
    data = json.loads((folder/"scores.json").read_text())
    groups = np.asarray(data["groups"])
    idx = np.stack([np.flatnonzero(groups==g) for g in sorted(set(groups))])
    if idx.shape!=(32,3):
        raise ValueError("Unexpected family grouping")
    fits = [json.loads((folder/f"fit_{s}.json").read_text()) for s in SEEDS]
    if any(x["script"]!=data["script"] or x["seed"]!=s or x["version"]!=folder.name for x,s in zip(fits,SEEDS)):
        raise ValueError("Provenance mismatch")
    audit = dict(scorer=data["job"], jobs=[f["job"] for f in fits],
                 max_scale_difference=max(x["alignment"]["max_scale_difference"] for x in data["seeds"].values()),
                 max_target_difference=max(x["alignment"]["max_target_difference"] for x in data["seeds"].values()))
    for name in ("random","cue"):
        audit[name] = {k:[x["exposure"][name][k] for x in fits] for k in fits[0]["exposure"][name]}
    budget = {}
    for block in ("pretraining","arms"):
        for key in fits[0][block]:
            row = fits[0][block][key]
            budget[key] = dict(params=row["parameters"], updates=row["updates"], predictions=row["predictions"],
                               seconds=[f[block][key]["seconds"] for f in fits])
    return dict(mse=scores(data, idx, "mse",draws),raw=scores(data,idx,"raw",draws),audit=audit,budget=budget)


def run(root):
    draws = np.random.default_rng(65433).integers(0,32,(20000,32))
    data = {v:summarize(root/v,draws) for v in VERSIONS}
    lines = ["# Does the reader learn to exploit informative frames?", "",
             "**Privileged diagnostic on the existing development families.** No selector is evaluated. The correct pair is supplied from the known cue timestamps. The primary gain is masked MSE minus correct-pair MSE, so positive values favor cue use. Forecast scores average +6 and +12 over all 5,120 standardized coordinates. Both variants share physical families.", "",
             "[Protocol and limits](protocol.md) · [Seed means, raw scores, family effects and interaction estimates](summary.json)", "",
             "## Primary gain and sibling substitution", "",
             "Swapped minus correct is the penalty for replacing the retained pair with another sibling's two frames at the very same timestamps. A positive penalty alone does not establish benefit over empty memory.", "",
             "| Representation / exposure / regime | Clean gain [95% interval] | Distractor gain | Clean swap penalty | Distractor swap penalty |",
             "|---|---:|---:|---:|---:|"]
    for name in NAMES.values():
        row = [uncertainty(data[v]["mse"]["cells"][name]["benefit"][k]) for k in ("masked","swapped") for v in VERSIONS]
        lines.append("| "+name.replace("_"," / ")+" | "+" | ".join(row)+" |")
    lines.extend(["", "## Factor effects on gain", "",
                  "Positive means that the level-1 condition increased the gain. The three changes are paired minus ordinary preprocessing, correct-cue minus random intervention, and integrated minus residual regime. Main effects average equally across other cells. Interactions measure changes in those differences. Rows with named conditioning levels hold those levels fixed.", "",
                  "| Factor or interaction | Clean [95% interval] | Distractors [95% interval] |", "|---|---:|---:|"])
    for label in data["v5b"]["mse"]["gain_effects"]["masked"]:
        row = [uncertainty(data[v]["mse"]["gain_effects"]["masked"][label]) for v in VERSIONS]
        lines.append("| "+label.replace(" | "," given ")+" | "+" | ".join(row)+" |")
    for v in VERSIONS:
        item = data[v]
        a = item["audit"]
        lines.extend(["", "## "+v, "",
                      "| Representation / exposure / regime | Masked | Correct | Wrong sibling | Other family | FIFO | Correct-pair identification |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for name in NAMES.values():
            cell = item["mse"]["cells"][name]
            row = [cell["means"][k] for k in MODES] + [cell["nearest"]["correct"]]
            lines.append("| "+name.replace("_"," / ")+" | "+" | ".join(f"{x:.6f}" for x in row)+" |")
        lines.extend(["",
                      f"Training pairs or singletons contained at least one marked frame on {100*np.mean(a['random']['any_hit']):.2f}% of all draws in the ordinary sampling arm and {100*np.mean(a['cue']['any_hit']):.2f}% in the explicit arm. The maximum scale ratio deviation from one was {a['max_scale_difference']:.3g}. After converting scales, the maximum absolute discrepancy in target coordinates was {a['max_target_difference']:.3g}.",
                      "", "### Incremental phase costs per seed", "",
                      "The first two rows represent recent-only pretraining, shared between both residual exposure conditions under each projection. Each recent model is then run once on 2,880 examples to cache its predictions. Timings are CPU medians across seeds.", "",
                      "| Phase | Trainable parameters | Updates | Predictions | Seconds |", "|---|---:|---:|---:|---:|"])
        for name,cost in item["budget"].items():
            lines.append(f"| {name.replace('_',' / ')} | {cost['params']:,} | {cost['updates']:,} | {cost['predictions']:,} | {np.median(cost['seconds']):.2f} |")
    lines.extend(["", "Reported 95% percentile intervals use 20,000 paired resamples of 32 families. All three siblings and all three fixed reader seeds stay paired. Inconclusive intervals include zero. Comparisons are exploratory and have no multiplicity correction. The historical and ordinary projections differ in both input and output construction. Training regimes differ in network design, stage count, capacity and regularization. No closed-loop success, selector quality or confirmation outcome follows from this experiment."])
    (root/"summary.json").write_text(json.dumps(dict(seeds=SEEDS,draws=len(draws),datasets=data),allow_nan=False,indent=2)+"\n")
    (root/"results.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,required=True)
    run(parser.parse_args().out)
