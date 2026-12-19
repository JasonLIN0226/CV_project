"""Replay PushT feedback, sampled credit and baseline scores from held-out predictions."""
from pathlib import Path
from random import Random

import numpy as np

from ._replay import load, paired, validate


def _cue_hit(kept, cue):
    return (kept[..., None] == cue[:, None, :]).any(axis=(-1, -2)).astype(float)


def _feedback(data, family):
    metrics = {}
    earlier_count = data["query"] - 6
    for key in ("dp_terminal", "dp_dense"):
        final = data[key + "_final"]
        last = final.mean(-1)
        early = data[key + "_early"].mean(-1)
        metrics[key] = dict(early=early, final=last, mixed=(early + last)/2,
                            all_clocks=(last + early * earlier_count)/(1 + earlier_count),
                            marker_hit=_cue_hit(data[key + "_kept"], data["cue"]),
                            identify=data[key + "_correct"].mean(-1),
                            h6=final[..., 0], h12=final[..., 1])
    result = {arm: {k: float(x.mean()) for k, x in row.items()} for arm, row in metrics.items()}
    delta = {k: (x - metrics["dp_terminal"][k]).mean(0) for k, x in metrics["dp_dense"].items()}
    result["paired"] = paired(delta, family, seed=7001, draws=20000)
    return result


def _mixed_start(data, family):
    arms = {}
    for arm in ("exact", "sampled"):
        # The training receipts averaged the two windows in float32.
        raw = data[arm + "_loss"]
        mixed = raw[:, :2].mean(1).astype(float)
        early, terminal, stochastic = raw.astype(float).transpose(1, 0, 2)
        arms[arm] = dict(mixed=mixed, early=early, terminal=terminal, stochastic=stochastic)
    keys = arms["exact"].keys()
    scores = {k: {arm: float(row[k].mean()) for arm, row in arms.items()} for k in keys}
    differences = {k: (arms["exact"][k] - arms["sampled"][k]).mean(0) for k in keys}
    scores["paired"] = paired(differences, family, seed=65433, draws=20000)
    scores["different_pairs"] = int((data["exact_kept"] != data["sampled_kept"]).any(-1).sum())
    return scores


def _matched(data, family):
    a, b = data["matched_real"], data["matched_imitation"]
    kept_a, kept_b = data["matched_real_kept"], data["matched_imitation_kept"]
    pafu = data["panel_pafu_kv_aux"]
    hit = _cue_hit(kept_b, data["cue"]) - _cue_hit(kept_a, data["cue"])
    diffs = dict(imitation_minus_real=(b-a).mean((0, 2)),
                 imitation_minus_real_h6=(b-a)[..., 0].mean(0),
                 imitation_minus_real_h12=(b-a)[..., 1].mean(0),
                 imitation_minus_pafu_h12=(b-pafu)[..., 1].mean(0),
                 imitation_minus_real_marker_rate=hit.mean(0))
    models = dict(real=a, imitation=b, pafu=pafu, full_history=data["matched_full_history"])
    scores = {k: losses.mean((0, 1)).tolist() for k, losses in models.items()}
    scores["same_pair"] = float((kept_a == kept_b).all(-1).mean())
    scores["paired"] = paired(diffs, family, seed=20261126, draws=50000)
    return scores


def _panel(data):
    result = {}
    for key, values in data.items():
        if key.startswith("panel_"):
            result[key[6:]] = values.mean((0, 1)).tolist()
        elif key.startswith("aggregate_"):
            result[key[10:]] = values.mean(0).tolist()
    return result


def _panel_contrast(data):
    # The original baseline report used Python's RNG, unlike the two DP studies.
    delta = data["panel_pafu_kv_aux"][..., 1] - data["panel_deletion_cost"][..., 1]
    families = delta.reshape(3, 32, 3).mean((0, 2)).tolist()
    rng = Random(20261204)
    draws = [sum(rng.choices(families, k=32))/32 for _ in range(50000)]
    return [float(delta.mean()), *np.quantile(draws, [.025, .975]).tolist()]


def verify(root: Path) -> dict:
    archive, expected = load(root)
    family = archive["family"]
    if not np.array_equal(family, np.repeat(np.arange(32), 3)):
        raise ValueError("Expected 32 complete PushT sibling trios")
    results = {}
    for version in ("v5b", "v5c"):
        data = {k[4:]: v for k, v in archive.items() if k.startswith(version + "_")}
        q = data["query"]
        if q.shape != (3, 96) or not np.all(q == q[0]) or (q <= 6).any():
            raise ValueError("Unmatched query clocks")
        for key, v in data.items():
            shape = (3, 96, 2)
            if key.startswith("aggregate_"):
                shape = (3, 2)
            elif key in ("exact_loss", "sampled_loss"):
                shape = (3, 3, 96)
            elif key == "cue":
                shape = (96, 3)
            elif key == "query":
                shape = (3, 96)
            if v.shape != shape or not np.isfinite(v).all() or (v < 0).any():
                raise ValueError(f"Invalid PushT record {key}")
            if key.endswith("_kept") and ((v[..., 0] >= v[..., 1]).any() or (v[..., 1] > q-4).any()):
                raise ValueError(f"Invalid retained pair in {key}")
        results[version] = dict(feedback=_feedback(data, family), mixed_start=_mixed_start(data, family),
                                matched=_matched(data, family), baselines=_panel(data))
        if version == "v5c":
            results[version]["pafu_minus_deletion_h12"] = _panel_contrast(data)
    validate(results, expected)
    return results
