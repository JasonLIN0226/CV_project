"""Replay Motion v2 check2 on paired episodes without model checkpoints."""
from pathlib import Path

import numpy as np

from ._replay import load, paired, validate


def verify(root: Path) -> dict:
    x, expected = load(root)
    family, query = x["family"], x["query"].astype(int)
    if family.shape != (1024,) or not np.array_equal(np.bincount(family), np.full(512, 2)):
        raise ValueError("Expected 512 complete Motion scene pairs")
    if query.shape != (1024,) or np.any(query <= 6) or x["cue"].shape != (1024, 2):
        raise ValueError("Invalid query or cue shape")
    hits, matched, deltas = {}, {}, {}
    for name in ("real", "imitation", "pafu_fresh", "pafu_registered", "full_history", "per_step"):
        loss = x[name]
        if loss.shape != (3, 1024, 2) or not np.isfinite(loss).all() or np.any(loss < 0):
            raise ValueError(f"Invalid Motion losses for {name}")
        row = dict(mse=float(loss.mean()), horizons=loss.mean((0, 1)).tolist())
        if name != "full_history":
            pair = x[name + "_kept"]
            if (pair.shape != loss.shape or np.any(pair < 0) or np.any(pair[..., 0] >= pair[..., 1])
                    or np.any(pair[..., 1] > query - 4)):
                raise ValueError(f"Invalid kept pair for {name}")
            hits[name] = np.all(pair == x["cue"], axis=-1).astype(float)
            row["cue_rate"] = float(hits[name].mean())
        if name != "per_step":
            matched[name] = row
    for name in ("imitation", "pafu_fresh", "pafu_registered"):
        deltas[name + "_minus_real"] = (x[name] - x["real"]).mean((0, 2))
    deltas["imitation_minus_real_cue_rate"] = (hits["imitation"] - hits["real"]).mean(0)

    # Earlier forecasts cover clocks 6 through q−1. Weight episodes equally.
    n = query - 6
    terminal = np.stack([x["real"], x["per_step"]])
    total = x["earlier_sum"]
    if total.shape != terminal.shape or np.any(total < 0):
        raise ValueError("Invalid earlier forecast sums")
    earlier = total / n[:, None]
    windows = dict(earlier=earlier, final_query=terminal, all_decisions=(total + terminal) / (n + 1)[:, None],
                   mixed_objective=(earlier + terminal) / 2,
                   cue_pair_at_query=np.stack([hits["real"], hits["per_step"]])[..., None])
    feedback = {}
    for key, values in windows.items():
        a, b = values.mean((1, 3))
        feedback[key] = dict(final_only=float(a.mean()), per_step=float(b.mean()))
        deltas["per_step_minus_final_" + key] = b - a

    def agreement(key):
        return float(np.all(x[key + "_kept"] == x["real_kept"], axis=-1).mean())

    result = dict(matched=matched, feedback=feedback,
                  paired=paired(deltas, family, draws=10000, seed=20261126),
                  forecasts_per_seed=int((n + 1).sum()),
                  same_pair_feedback=agreement("per_step"), same_pair_targets=agreement("imitation"))
    validate(result, expected)
    return result
