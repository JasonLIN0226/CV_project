"""Paired transfer contrasts and post-fit cue audit for the A6 crossover."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty
from scripts.evaluate.acquisition_pusht import pair_eval_inputs
from scripts.train_scorer import acquisition_pusht_crossover as X

A = X.A
STARTS = X.OBJECTIVES
CELLS = [(a, b) for a in STARTS for b in STARTS]
ARMS = ["cold_DP"] + [a+"_B0" for a in STARTS] + [f"{a}_{b}_{k}" for a, b in CELLS for k in ("CE", "DP")]
METRICS = ("terminal", "early", "mixed", "stochastic", "cue")
EFFECTS = {
    "feedback_final": "Switch feedback after final start",
    "feedback_mixed": "Switch feedback after mixed start",
    "start_final": "Switch start for final feedback",
    "start_mixed": "Switch start for mixed feedback",
    "feedback": "Feedback effect averaged over starts",
    "start": "Start effect averaged over feedback schedules",
    "interaction": "Feedback effect at mixed start minus that at final start",
}


def validate(pack, version, seed, folder):
    sig, logs = pack["fit"]["signature"], pack["fit"]["arms"]
    if (sig["seed"], sig["variant"], sig["selector"]) != (seed, version, A.SEEDS[seed]):
        raise ValueError("Unexpected seed grid")
    if set(logs) != set(ARMS) or set(pack["scores"]) != set(ARMS):
        raise ValueError("Unbalanced arms")
    if logs["cold_DP"]["updates"] != 1350:
        raise ValueError("Cold DP updates differ from warm DP")
    for arm in ARMS:
        if logs[arm]["sha256"] != A.sha(folder / f"{arm}.pt"):
            raise ValueError(f"Changed {arm} checkpoint")
    for a, b in CELLS:
        initial = logs[a+"_B0"]
        ce, dp = [logs[f"{a}_{b}_{k}"] for k in ("CE", "DP")]
        if not (initial["pool_sha256"] == ce["pool_sha256"] and
                (initial["label_sha256"] == ce["label_sha256"]) == (a == b) and
                dp["initial_sha256"] == ce["initial_sha256"] == initial["sha256"] and
                ce["dp_steps"] == dp["updates"] == 1350 and
                ce["target_mac"] == dp["actual_mac"] and
                2*abs(ce["actual_mac"] - dp["actual_mac"]) <= ce["pool_mac"] and
                all(x["seconds"] > 0 and x["updates"] > 0 for x in (ce, dp))):
            raise ValueError("Failed matching check")
        other = logs[a+"_"+("terminal" if b == "mixed" else "mixed")+"_CE"]
        if other["updates"] != ce["updates"] or other["actual_mac"] != ce["actual_mac"]:
            raise ValueError("Unequal CE schedules")
    for score in pack["scores"].values():
        np.testing.assert_allclose(score["mixed"], np.mean([score["terminal"], score["early"]], 0),
                                   rtol=1e-6, atol=1e-6)


def contrasts(values, draws):
    cells, gains = {}, {}
    for s, o in CELLS:
        tag = f"{s}_{o}"
        start, ce, dp = [values[k] for k in (s+"_B0", tag+"_CE", tag+"_DP")]
        gains[s, o] = ce-dp
        cells[tag] = {key: paired(delta, draws)
                      for key, delta in (("gain", ce-dp), ("B0_CE", start-ce), ("B0_DP", start-dp))}
    ff, fm, mf, mm = [gains[s, o] for s, o in CELLS]
    effects = dict(feedback_final=fm-ff, feedback_mixed=mm-mf, start_final=mf-ff, start_mixed=mm-fm,
                   feedback=(fm-ff+mm-mf)/2, start=(mf-ff+mm-fm)/2, interaction=(mm-mf)-(fm-ff))
    return dict(warm_minus_cold=paired(values["terminal_terminal_DP"]-values["cold_DP"], draws),
                means={a: v.mean() for a, v in values.items()},
                by_seed={a: v.mean(1).tolist() for a, v in values.items()}, cells=cells,
                effects={k: paired(v, draws) for k, v in effects.items()})


def aggregate(args, version, draws):
    folder = args.out / version
    root = args.work / X.T.SOURCE / version
    seeds = list(A.SEEDS)[:args.seeds]
    packs = [json.loads((folder / f"crossover_{s}.json").read_text()) for s in seeds]
    groups = json.loads((root / "groups.json").read_text())
    ids = np.stack([np.flatnonzero(np.array(groups) == g) for g in sorted(set(groups))])
    if ids.shape != (32, 3) or any(p["families"] != groups for p in packs):
        raise ValueError("Misaligned physical families")
    for p, s in zip(packs, seeds):
        validate(p, version, s, args.work / args.out.name / version / f"reader_{s}")
        sig, ref = p["fit"]["signature"], packs[0]["fit"]["signature"]
        if any(sig[k] != ref[k] for k in ("torch", "gpu", "train", "code")) or p["development"] != packs[0]["development"]:
            raise ValueError("World-model input or hardware mismatch")
    if A.sha(root / "validation.pt") != packs[0]["development"]["input_sha256"]:
        raise ValueError("Changed development pack")
    d, b = [A.load(root / f, "cpu") for f in ("validation.pt", "bases.pt")]
    _, marks, _, _ = pair_eval_inputs(args.source, version, groups, d, b)
    for p in packs:
        for arm, score in p["scores"].items():
            kept = np.asarray(score["kept"])
            if kept.shape != (96, 2) or not ((kept[:, 0] >= 0) & (kept[:, 0] < kept[:, 1])
                                             & (kept[:, 1] <= d["q"].numpy()-A.R)).all():
                raise ValueError("Invalid deployed pair")
            score["cue"] = (kept[:, :, None] == marks.numpy()[:, None]).any(axis=(1, 2)).astype(float)
    results = {}
    for metric in METRICS:
        values = {}
        for arm in ARMS:
            x = np.array([p["scores"][arm][metric] for p in packs])
            if x.shape != (len(seeds), 96) or not np.isfinite(x).all():
                raise ValueError("Invalid episode scores")
            values[arm] = x[:, ids].mean(axis=2)
        results[metric] = contrasts(values, draws)
    stats = results["terminal"]
    tests = dict(gain=stats["cells"]["terminal_mixed"]["gain"]["lo"] > 0,
                 feedback=stats["effects"]["feedback_final"]["lo"] > 0,
                 interaction=stats["effects"]["interaction"]["hi"] < 0)
    return dict(results=results, fits=[p["fit"] for p in packs],
                deployment_changes=[{k: s["factorized_changes"] for k, s in p["scores"].items()} for p in packs],
                criteria={k: bool(v) for k, v in tests.items()}, transfer=all(tests.values()))


def report(args):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    data = {v: aggregate(args, v, draws) for v in ("v5b", "v5c")}
    suffix = {1: "_first", 2: "_interim", 3: ""}[args.seeds]
    lines = ["# Does the PushT crossover transfer to a world model trained without cue labels?", "",
             f"[Design](protocol.md) · [Fitted models and per-seed effects](summary{suffix}.json)", "",
             f"Development data only. The {args.seeds} seed pair(s) and three siblings are averaged within each of 32 physical families. "
             "Paired 95% intervals use 20,000 family draws, conditional on these fits. Intervals are unadjusted. "
             "Positive CE − DP favors exact DP. Positive B0 − DP means DP improved upon the untouched supervised start.", "",
             "Each selector has two historical slots. The world model was trained with access to the full archive and stays frozen. "
             "Final and early MSE both average +6 and +12 forecasts. Mixed gives equal weight to the final query and the mean over all earlier queries.", ""]
    for version, x in data.items():
        m = x["results"]
        lines.extend(["## "+("Clean" if version == "v5b" else "Distractors"), "",
                      "All three transfer criteria passed." if x["transfer"] else
                      "The three transfer criteria were not all met. Inconclusive intervals leave transfer unresolved.", "",
                      "### Greedy final MSE", "",
                      "| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for a, b in CELLS:
            p = m["terminal"]
            key = a+"_"+b
            vals = [f"{p['means'][k]:.6f}" for k in (a+"_B0", key+"_CE", key+"_DP")]
            vals.extend(uncertainty(p["cells"][key][k]) for k in ("gain", "B0_DP", "B0_CE"))
            lines.append("| "+" | ".join([a, b]+vals)+" |")
        lines.extend(["", "### Changes in the advantage of DP", "",
                      "Every switch goes from final-only to mixed. The interaction measures how the feedback effect differs between the starts.", "",
                      "| Contrast | Final | Early | Mixed |", "|---|---:|---:|---:|"])
        for k, title in EFFECTS.items():
            lines.append("| "+title+" | "+" | ".join(uncertainty(m[z]["effects"][k]) for z in METRICS[:3])+" |")
        lines.extend(["", "### Does DP improve the combined loss?", "",
                      "| Start | Feedback | Mixed CE − DP | Mixed B0 − DP | Early CE − DP |", "|---|---|---:|---:|---:|"])
        for a, b in CELLS:
            key = a+"_"+b
            lines.append("| "+a+" | "+b+" | "+" | ".join(uncertainty(m[z]["cells"][key][c]) for z, c in
                         (("mixed", "gain"), ("mixed", "B0_DP"), ("early", "gain")))+" |")
        lines.extend(["", "### Matched H200 warm and cold fits", "",
                      "Terminal warm DP minus cold DP on final greedy MSE was "
                      +uncertainty(m["terminal"]["warm_minus_cold"])+". Both used 1,350 DP steps. "
                      "Warm DP received additional supervised pretraining.", "",
                      "### Readouts and added compute", "",
                      "Cue retention is the fraction of greedy terminal pairs that include a marked frame. "
                      "Only this post-training readout uses annotations. Stochastic MSE averages over the current policy at temperature one. "
                      "Updates count the listed training phase alone. Times are means across the fitted seeds.", "",
                      "| Arm | Final | Early | Mixed | Stochastic final | Cue kept | Updates | Seconds |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm in ARMS:
            fits = [e["arms"][arm] for e in x["fits"]]
            counts = sorted(set(str(e["updates"]) for e in fits))
            vals = [f"{m[k]['means'][arm]:.6f}" for k in METRICS]
            lines.append("| "+" | ".join([arm]+vals+[", ".join(counts), f"{np.mean([e['seconds'] for e in fits]):.1f}"])+" |")
        lines.append("")
    report = dict(data=data, seeds=args.seeds, bootstrap=65433, draws=len(draws), job=os.environ["SLURM_JOB_ID"])
    X.write_json(args.out / f"summary{suffix}.json", report)
    (args.out / f"results{suffix}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "work", "out"):
        parser.add_argument("--"+path, type=Path, required=True)
    parser.add_argument("--seeds", choices=(1, 2, 3), type=int, default=3)
    report(parser.parse_args())
