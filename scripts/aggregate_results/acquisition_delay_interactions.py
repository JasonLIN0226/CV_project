"""Paired differences of schedule contrasts under a display-time intervention."""
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results import check_pusht_panels_20261213 as audit

OUT = audit.DELAY
CONTROLS = ("shuffled", "native")


def paired(delta, weights):
    if delta.shape != (9, 96) or not np.isfinite(delta).all():
        raise ValueError("Incomplete physical family grid")
    means = delta.reshape(9, 32, 3).mean((0, 2))
    lo, hi = np.percentile(weights @ means, [2.5, 97.5])
    return dict(diff=means.mean(), lo=lo, hi=hi, seed_diff=delta.mean(1).tolist(), families=means.tolist())


def analyze():
    audit.delay(9)
    report = audit.read(OUT/"results.json")
    weights = audit.bootstrap(20261212)
    rows = {}
    for variant in audit.VERSIONS:
        ref = report["datasets"][variant]["panels"]
        fits = [audit.delay_fit(variant, m, a) for m, a in audit.GRID]
        study = rows[variant] = {}
        for obj in audit.TASKS:
            contrasts = study[obj] = {}
            ordered = np.stack([f[obj+"_increasing"] for f in fits])
            for ctrl in CONTROLS:
                delta = ordered - np.stack([f[obj+"_"+ctrl] for f in fits])
                contrasts[ctrl] = {}
                for i, metric in enumerate(audit.METRICS):
                    point = contrasts[ctrl][metric] = {}
                    for k, panel in enumerate(audit.PANEL):
                        point[panel] = paired(delta[:, k, :, i], weights)
                        for key, val in ref[panel][obj][metric]["contrasts"][ctrl].items():
                            if key in point[panel]:
                                audit.close(point[panel][key], val, key)
                    shift = delta[:, 1, :, i]-delta[:, 0, :, i]
                    point["change"] = paired(shift, weights)
                    audit.close(point["change"]["diff"], point["long"]["diff"]-point["native"]["diff"], metric)
    return dict(grid=audit.GRID, rows=rows, draws=len(weights), seed=20261212,
                source=audit.digest(OUT/"results.json"), script=audit.digest(Path(__file__)),
                verifier=audit.digest(Path(audit.__file__)))


def render(r):
    lines = ["# Does the training order matter more when the display moves to reset?", "",
             "This is a secondary analysis added after reading the [nine-pair results](results.md). "
             "The primary mixed-error comparison with distractors on the original episodes remains inconclusive. "
             "The earlier display is a separate stress test.", "",
             "Δ equals the error with increasing delays minus the control error. The last column subtracts the "
             "original Δ from the reset-display Δ within each episode and fitted seed pair. Negative change means a "
             "larger relative benefit of increasing delay on the stress test. Shuffled training uses exactly the same "
             "examples as increasing training. Native training never uses the shorter-delay edits.", "",
             "| Rendering | Training | Control | Original Δ | Reset Δ | Paired change [95%] |",
             "|---|---|---|---:|---:|---:|"]
    for v, study in r["rows"].items():
        variant = "Clean" if v == "v5b" else "Distractors"
        for t in ("mixed", "terminal"):
            for ctrl in CONTROLS:
                data = study[t][ctrl][t]
                lines.append(f"| {variant} | {t} | {ctrl} | {data['native']['diff']:+.6f} | "
                             f"{data['long']['diff']:+.6f} | {audit.interval(data['change'])} |")
    lines += ["", "## Components after mixed training", "",
              "| Rendering | Control | Final MSE change | Earlier MSE change | Change in hit rate, fraction |",
              "|---|---|---:|---:|---:|"]
    for v, study in r["rows"].items():
        for ctrl in CONTROLS:
            variant = "Clean" if v == "v5b" else "Distractors"
            a = study["mixed"][ctrl]
            lines.append(f"| {variant} | {ctrl} | "+" | ".join(
                audit.interval(a[key]["change"]) for key in ("terminal", "early", "hit"))+" |")
    lines += ["", "Moving the three-frame display to reset increases the time to the final prediction. "
              "It also places two frames in memory before the first eviction and changes which observations earlier "
              "queries predict. The change cannot isolate delay alone. A hit means either retained frame belongs "
              "to the display. Positive hit changes favor increasing training.", "",
              "These are 32 reused development families, each averaged over three siblings and nine fixed seed "
              "combinations. The same 20,000 paired family draws give unadjusted percentile intervals. "
              "[By-family and per-seed effects](interactions.json) · [Code](../../scripts/aggregate_results/acquisition_delay_interactions.py)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    result = analyze()
    with (OUT/"interactions.json").open("x") as fp:
        json.dump(result, fp, allow_nan=False)
    with (OUT/"interactions.md").open("x") as fp:
        fp.write(render(result))
