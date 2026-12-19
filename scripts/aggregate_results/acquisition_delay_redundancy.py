"""Exploratory post-fit decomposition by number of selected display frames."""
import argparse
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results import acquisition_delay as R

D, A, X, P = R.D, R.A, R.X, R.P


def extract(scores, marks):
    scores = np.asarray(scores)
    idx = scores[:, 7:].astype(int)
    count = (idx[:, :, None] == marks[:, None]).any(2).sum(1)
    np.testing.assert_array_equal(count > 0, scores[:, 3])
    return dict(count=count, gap=idx[:, 1]-idx[:, 0], final=scores[:,0], early=scores[:,1], mixed=scores[:,2])


def audit(reference, changed, ids, draws):
    def estimate(x):
        return R.paired(x[:,ids].mean(2), draws)

    a, b = reference["count"], changed["count"]
    summary = dict(delta_two=estimate((b == 2)*1.-(a == 2)*1.),
                   delta_one=estimate((b == 1)*1.-(a == 1)*1.), delta_gap=estimate(changed["gap"]-reference["gap"]))
    losses = {k:changed[k]-reference[k] for k in ("final","early","mixed")}
    summary.update({f"delta_{k}":estimate(x) for k,x in losses.items()})
    transitions = {}
    for i in range(3):
        for j in range(3):
            mask = (a == i) & (b == j)
            records = {k:estimate(x*mask) for k,x in losses.items()}
            transitions[f"{i}_to_{j}"] = dict(rate=estimate(mask), contribution=records)
    for k in losses:
        np.testing.assert_allclose(sum(r["contribution"][k]["diff"] for r in transitions.values()),
                                   summary["delta_"+k]["diff"], atol=1e-10)
    return dict(summary=summary, transitions=transitions)


def aggregate(args, v, grid, draws):
    metadata = args.out/v/"diagnostic_validation.json"
    file = args.work/args.out.name/v/"diagnostic_validation.pt"
    if P.read(metadata)["sha256"] != P.digest(file):
        raise ValueError("Diagnostic evidence changed")
    diagnostic = A.load(file, "cpu")
    marks = diagnostic["native"].numpy()
    groups = np.asarray(diagnostic["groups"])
    ids = np.stack([np.flatnonzero(groups == g) for g in sorted(set(groups))])
    if ids.shape != (32, 3):
        raise ValueError("Unpaired development set")
    data = {}
    for s, a in grid:
        pack = P.read(args.out/v/f"{s}_{a}.json")
        R.validate(pack, args, v, s, a)
        np.testing.assert_array_equal(groups, pack["families"])
        for k, scores in pack["final"].items():
            data.setdefault(k, []).append(extract(scores[0], marks))
    values = {k:{column:np.stack([x[column] for x in rows]) for column in rows[0]} for k,rows in data.items()}
    estimates = {}
    for name, v0 in values.items():
        rates = {f"n{i}":R.paired((v0["count"] == i)[:,ids].mean(2), draws) for i in range(3)}
        estimates[name] = dict(**rates, gap=R.paired(v0["gap"][:,ids].mean(2), draws))
    comparisons = {k:audit(values[k], values[obj+"_increasing"], ids, draws) for obj in X.OBJECTIVES
                   for k in (obj+"_native", obj+"_shuffled")}
    return dict(estimates=estimates, comparisons=comparisons)


def render(report):
    count = len(report["grid"])
    lines = ["# Exploratory · Which observations share the two slots?", "",
             f"Original development histories only. {count} matched seed combinations per listed rendering. "
             "This diagnostic was chosen after inspecting the first clean result. It uses fixed final predictions "
             "and evaluation-only display times. No policy was refit and no forecast recomputed.", "",
             "Each display lasts three frames. The [prior frozen A6 diagnostic](../acquisition_pusht_20261212/cue_count.md) "
             "found a lower average final loss for pairs with one display frame than pairs with two. "
             "A hit on its own cannot distinguish these outcomes.", "",
             "| Rendering | Feedback | Schedule | None | One | Two | Mean gap in frames |",
             "|---|---|---|---:|---:|---:|---:|"]
    for v,result in report["datasets"].items():
        for name, r in result["estimates"].items():
            obj, arm = name.split("_")
            lines.append(f"| {v} | {obj} | {arm} | {r['n0']['diff']:.1%} | {r['n1']['diff']:.1%} | "
                         f"{r['n2']['diff']:.1%} | {r['gap']['diff']:.2f} |")
    lines += ["", "### Contribution from trajectories changing from two display frames to one", "",
              "Subtract each control from increasing delay. A trajectory in this subgroup contributes its observed "
              "loss difference. All others contribute zero. Summing all nine subgroup contributions recovers the "
              "overall contrast. Negative indicates lower error for increasing delay. The intervals resample 32 "
              "physical families, preserving siblings and fixed seeds.", "",
              "| Rendering | Feedback | Control | Share changing 2 → 1 | Total Δ final MSE | 2 → 1 contribution to Δ final MSE |",
              "|---|---|---|---:|---:|---:|"]
    for v,result in report["datasets"].items():
        for ref, data in result["comparisons"].items():
            obj, control = ref.split("_")
            t = data["transitions"]["2_to_1"]
            lines.append(f"| {v} | {obj} | {control} | {t['rate']['diff']:.1%} | "
                         f"{R.uncertainty(data['summary']['delta_final'])} | "
                         f"{R.uncertainty(t['contribution']['final'])} |")
    lines.extend(["", "Membership depends on both selectors. Retained ages, companion content and error difficulty "
                  "can all vary with membership. The decomposition describes how the difference is distributed. "
                  "It cannot determine whether a second display frame caused a forecast to worsen.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    for name in ("out","work"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--pairs", type=int, choices=(1,3,9), required=True)
    parser.add_argument("--clean-only", action="store_true")
    args = parser.parse_args()
    draws = np.random.default_rng(20261212).integers(0,32,(20000,32))
    grid = [D.identity(2*i)[1:] for i in range(args.pairs)]
    versions = ("v5b",) if args.clean_only else P.VARIANTS
    report = dict(job=os.environ["SLURM_JOB_ID"], script=P.digest(Path(__file__)), grid=grid,
                  datasets={v:aggregate(args,v,grid,draws) for v in versions})
    prefix = "redundancy_clean_" if args.clean_only else "redundancy_"
    path = args.out / (prefix+str(args.pairs))
    text = render(report)
    X.write_json(path.with_suffix(".json"), report)
    path.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
