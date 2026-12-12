"""Exploratory, post hoc: which cue frames the attention policy keeps on Motion v2, and what that costs.

    python scripts/aggregate_results/motion_v2_attention_separation.py <step-3/4 archive (.../step3_4_recovery1/gpu)> <out.json>

Reads only the archived online validation of job 17925 (ordinary interval): the kept pair of each of the 192
validation episodes (online/ordinary/traces/<method>/seed_17.json) and the frozen readers' position losses
(online/ordinary/raw_losses/<method>.npz, mean over the three readers). The cue pair is the reference "b":
[first visible frame after the kick, last frame before the ball is hidden]. Nothing is recomputed on a model.
"""
import json
import sys
from pathlib import Path

import numpy as np

G, OUT = Path(sys.argv[1]) / "online" / "ordinary", Path(sys.argv[2])


def kept(method):
    rows = json.loads((G / "traces" / method / "seed_17.json").read_text())["rows"]
    return [r["episode_id"] for r in rows], np.array([r["kept"] for r in rows])


def losses(method):
    """[192 episodes, 2 horizons]: mean over readers (and the replicated runs), scene pairs then siblings."""
    with np.load(G / "raw_losses" / f"{method}.npz") as z:
        return z["position"].reshape(-1, 96, 2, 2).mean(0).reshape(192, 2)


def interval(diff, seed=0, n=5000):
    pairs = diff.reshape(96, 2).mean(1)
    boot = pairs[np.random.default_rng(seed).integers(0, 96, (n, 96))].mean(1)
    return {"difference": float(pairs.mean()), "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


ids, attention = kept("baseline_attention")
for method in ("reference_b", "reference_last_visible", "reference_posthoc_best"):
    assert kept(method)[0] == ids
cue, last, best = (kept(m)[1] for m in ("reference_b", "reference_last_visible", "reference_posthoc_best"))
L = {name: losses(m) for name, m in (("attention", "baseline_attention"), ("cue_pair", "reference_b"),
                                     ("last_two_visible", "reference_last_visible"), ("best_pair_after_the_fact", "reference_posthoc_best"))}
first, end = cue[:, 0], cue[:, 1]


def describe(pairs):
    return {"keeps_last_cue_frame": float((pairs == end[:, None]).any(1).mean()),
            "keeps_first_cue_frame": float((pairs == first[:, None]).any(1).mean()),
            "is_cue_pair": float(((pairs[:, 0] == first) & (pairs[:, 1] == end)).mean()),
            "both_between_first_and_last_cue_frame": float(((pairs[:, 0] >= first) & (pairs[:, 1] <= end)).mean()),
            "frames_apart": float((pairs[:, 1] - pairs[:, 0]).mean())}


def by_separation(pairs, loss):
    gap, out = pairs[:, 1] - pairs[:, 0], {}
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 99)):
        m = (gap >= lo) & (gap <= hi)
        if m.any():
            out[f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 99 else f"{lo}+")] = {"episodes": int(m.sum()), "+3": float(loss[m, 0].mean())}
    return out


def by_end_and_separation(pairs, loss, reference):
    """Does the error follow the separation once we fix whether the last cue frame was kept?"""
    has_end, gap, out = (pairs == end[:, None]).any(1), pairs[:, 1] - pairs[:, 0], {}
    for keeps in (True, False):
        for lo, hi, name in ((1, 1, "1"), (2, 2, "2"), (3, 99, "3+")):
            m = (has_end == keeps) & (gap >= lo) & (gap <= hi)
            if m.any():
                out[f"last cue frame {'kept' if keeps else 'dropped'}, {name} apart"] = {
                    "episodes": int(m.sum()), "+3": float(loss[m, 0].mean()), "cue_pair_+3_same_episodes": float(reference[m, 0].mean())}
    design = np.stack([np.ones(len(gap)), gap, end - pairs[:, 1]], 1)
    slope = np.linalg.lstsq(design, loss[:, 0], rcond=None)[0]
    out["least_squares_+3"] = {"intercept": float(slope[0]), "per_frame_apart": float(slope[1]),
                               "per_frame_newest_kept_is_older_than_last_cue_frame": float(slope[2])}
    return out


same = (attention == cue).all(1)
result = {
    "source": "archived online validation, job 17925, ordinary interval, 192 episodes, +3 position MSE, mean of three readers",
    "mean_+3": {k: float(v[:, 0].mean()) for k, v in L.items()},
    "kept_pairs": {"attention": describe(attention), "cue_pair": describe(cue), "last_two_visible": describe(last),
                   "best_pair_after_the_fact": describe(best)},
    "loss_by_frames_apart": {"attention": by_separation(attention, L["attention"]), "cue_pair": by_separation(cue, L["cue_pair"]),
                             "last_two_visible": by_separation(last, L["last_two_visible"])},
    "attention_by_last_cue_frame_and_separation": by_end_and_separation(attention, L["attention"], L["cue_pair"]),
    "best_pair_after_the_fact_outside_the_cue_window": {
        "has_a_frame_before_the_first_cue_frame": float((best < first[:, None]).any(1).mean()),
        "has_a_frame_after_the_ball_is_hidden": float((best > end[:, None]).any(1).mean())},
    "attention_keeps_the_cue_pair": {"episodes": int(same.sum()), "attention_+3": float(L["attention"][same, 0].mean())},
    "attention_keeps_another_pair": {"episodes": int((~same).sum()), "attention_+3": float(L["attention"][~same, 0].mean()),
                                     "cue_pair_+3": float(L["cue_pair"][~same, 0].mean())},
    "attention_minus_cue_pair_+3": interval(L["attention"][:, 0] - L["cue_pair"][:, 0]),
    "attention_minus_last_two_visible_+3": interval(L["attention"][:, 0] - L["last_two_visible"][:, 0]),
}
OUT.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
