"""Optional one-time export. Supply the archive's runs directory as an argument."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def estimate(row):
    return [row["difference"], *row["ci95"]]


def export(runs, dest):
    matched = runs / "matched_targets_20261210"
    feedback = runs / "motion_v2_per_step_20261210"
    summary = read(matched / "motion_summary.json")
    control = read(feedback / "summary.json")
    with np.load(feedback / "check2.npz") as panel:
        ids, family, cue = panel["ids"], panel["scene_pairs"], panel["cue_pair"]
        q, seeds = panel["q"], panel["seeds"]
        np.testing.assert_array_equal(seeds, [17, 29, 43])
        np.testing.assert_array_equal(panel["arms"], ["final_only", "per_step"])
        pos = panel["position_mse"]
        rows = np.arange(len(q))
        final = pos[:, :, rows, q]
        kept = panel["kept"][:, :, rows, q]
        earlier = (np.arange(pos.shape[3]) >= 6) & (np.arange(pos.shape[3]) < q[:, None])
        total = np.where(earlier[None, None, :, :, None], pos, 0).sum(axis=3)
    table = dict(family=np.unique(family, return_inverse=True)[1].astype("int16"),
                 cue=cue.astype("int8"), query=q.astype("int8"), earlier_sum=total,
                 per_step=final[1], per_step_kept=kept[1].astype("int8"))
    if len(np.unique(ids)) != 1024 or len(np.unique(family)) != 512:
        raise ValueError("Motion cohort mismatch")
    for name, keys in [("motion", ["real", "imitation"]), ("pafu", ["pafu_fresh", "pafu_registered"])]:
        for seed in seeds:
            with np.load(matched / "motion" / f"{name}_seed{seed}.npz") as data:
                for field, expected in [("ids", ids), ("pairs", family), ("cue", cue)]:
                    np.testing.assert_array_equal(data[field], expected)
                for key in keys:
                    table.setdefault(key, []).append(data[key + "_loss"])
                    table.setdefault(key + "_kept", []).append(data[key + "_kept"].astype("int8"))
    np.testing.assert_array_equal(table["real_kept"], kept[0])
    np.testing.assert_allclose(table["real"], final[0], rtol=0, atol=1e-12)
    with np.load(matched / "motion/full_history_check2.npz") as full:
        for field, expected in [("ids", ids), ("pairs", family), ("reader_seeds", seeds), ("horizons", [3, 6])]:
            np.testing.assert_array_equal(full[field], expected)
        table["full_history"] = full["losses"]
    target = {k: {metric: row[metric] for metric in ("mse", "horizons", "cue_rate") if metric in row}
              for k, row in summary["methods"].items()}
    intervals = {k: estimate(v) for k, v in summary["paired"].items()}
    train = {}
    for endpoint in ("earlier", "final_query", "all_decisions", "mixed_objective", "cue_pair_at_query"):
        row = control["endpoints"][endpoint]
        train[endpoint] = {arm: row[arm]["mean"] for arm in control["arms"]}
        intervals["per_step_minus_final_" + endpoint] = estimate(row["per_step_minus_final_only"])
    result = dict(matched=target, feedback=train, paired=intervals,
                  forecasts_per_seed=control["decision_forecasts_per_policy"],
                  same_pair_feedback=control["matched_final_pair_fraction"],
                  same_pair_targets=summary["same_pair_a_b"])
    path = dest / "episodes.npz"
    np.savez_compressed(path, **table)
    data = dict(expected=result, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (dest / "reference.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(__file__).resolve().parent)
