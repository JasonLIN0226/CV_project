"""Motion v2, exact-risk scorer: put the per-arm, per-seed training jobs together.

    python scripts/aggregate_results/motion_v2_exact_risk.py <parts folder> <out.json>

Each job of scripts/train_scorer/motion_v2_exact_risk.py run with --arms <arm> --seeds <seed> writes
<parts folder>/<arm>_seed<seed>/exact_risk_seed0.json and exact_risk_losses.npz (per-episode losses of that
seed, with episode and scene-pair ids). This script checks that the parts scored the same episodes with the
same settings and the same attention policy, stacks the seeds of each arm, and computes what one job over all
seeds reports: means over seeds and the differences from the attention policy and from the hand rule, paired by
scene pair (evaluation/metrics/motion_v2.paired). Blocks that do not depend on the seed (software checks,
reproduction of version 2, controls, prior sharpness) are copied from the first part. Nothing is recomputed on a
model. The arms may be version 3's (fit512, fit1536) or version 4's (stats, frames_stats), which also score check2.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from bounded_memory.evaluation.metrics import motion_v2 as metrics  # noqa: E402

SPLITS = ("fit", "dev", "holdout", "check", "check2")       # scored when the parts have them
SHARED = ("software_checks", "stat_checks", "reproduction", "salient_rule", "controls", "calibration")
SETTINGS = ("epochs", "batch_episodes", "lr", "weight_decay", "width", "alpha_grid", "alpha_tolerance",
            "rule_thresholds", "check_pairs", "extra_fit_pairs", "check2")
PER_KEPT_PAIR = ("keeps_last_cue_frame", "keeps_first_cue_frame", "is_cue_pair", "both_cue_frames", "frames_apart")


def load(folder):
    """{(arm, seed): (record, arrays)} of every part under `folder`."""
    parts = {}
    for path in sorted(Path(folder).glob("*/exact_risk_seed0.json")):
        record = json.loads(path.read_text())
        block = record["config_block"]
        if len(block["arms"]) != 1 or len(block["seeds"]) != 1:
            raise SystemExit(f"{path.parent} is not one arm and one seed: {block['arms']} {block['seeds']}")
        with np.load(path.with_name("exact_risk_losses.npz")) as f:
            arrays = {k: f[k] for k in f.files}
        key = (block["arms"][0], int(block["seeds"][0]))
        if key in parts:
            raise SystemExit(f"{key} is in two folders")
        parts[key] = (record, arrays)
    if not parts:
        raise SystemExit(f"no parts under {folder}")
    return parts


def check_same(parts):
    """The parts must share code, settings, episodes and the attention policy's losses; returns the first part."""
    (first, reference), problems = next(iter(parts.values())), []
    for key, (record, arrays) in parts.items():
        if record["source_sha256"] != first["source_sha256"]:
            problems.append(f"{key}: package sources differ")
        if any(record["config_block"].get(k) != first["config_block"].get(k) for k in SETTINGS):
            problems.append(f"{key}: settings differ")
        for s in SPLITS:
            if (f"episode__{s}" in arrays) != (f"episode__{s}" in reference):
                problems.append(f"{key}: {s} is scored in some parts only")
            elif f"episode__{s}" in arrays and not (
                    np.array_equal(arrays[f"episode__{s}"], reference[f"episode__{s}"])
                    and np.array_equal(arrays[f"attention__{s}"], reference[f"attention__{s}"])):
                problems.append(f"{key}: episodes or attention losses differ on {s}")
    if problems:
        raise SystemExit("parts do not belong together:\n  " + "\n  ".join(problems))
    return first, reference


def combine(folder):
    parts = load(folder)
    first, reference = check_same(parts)
    scored = [s for s in SPLITS if f"episode__{s}" in reference]
    out = {"task": "exact_risk", "environment": "motion_v2", "combined_from": str(folder),
           "parts": {f"{arm}_seed{seed}": {k: record[k] for k in ("slurm_job_id", "host", "device", "seconds", "torch")}
                     for (arm, seed), (record, _) in parts.items()},
           "source_sha256": first["source_sha256"], "config_block": {k: first["config_block"].get(k) for k in SETTINGS},
           **{k: first[k] for k in SHARED if k in first}, "arms": {}}
    for arm in sorted({arm for arm, _ in parts}):
        seeds = sorted(seed for a, seed in parts if a == arm)
        records = [parts[arm, seed][0] for seed in seeds]
        entry = {"seeds": seeds, "fit_episodes": records[0]["arms"][arm]["fit_episodes"],
                 **({"inputs": records[0]["arms"][arm]["inputs"]} if "inputs" in records[0]["arms"][arm] else {}),
                 "histories": {str(s): r["arms"][arm]["histories"][str(s)] for s, r in zip(seeds, records)},
                 "selected_epochs": {str(s): r["arms"][arm]["selected_epochs"][str(s)] for s, r in zip(seeds, records)}}
        out.setdefault("splits", {}).update(records[0]["splits"])
        out.setdefault("ranges", {}).update(records[0]["ranges"])
        for which in ("last", "dev_selected"):
            entry[which] = {}
            for s in scored:
                stack = np.concatenate([parts[arm, seed][1][f"{arm}__{which}__{s}"] for seed in seeds])    # [seeds, E, 2]
                losses = stack.mean(0)
                row = {"+3": float(losses[:, 0].mean()), "+6": float(losses[:, 1].mean()), "mean": float(losses.mean()),
                       "mean_per_seed": stack.mean((1, 2)).tolist()}
                if which == "last":                                   # what the first seed's kept pairs are
                    row.update({k: records[0]["arms"][arm][which][s][k] for k in PER_KEPT_PAIR})
                pairs = [{"rec": {"pair": p}} for p in reference[f"pair__{s}"]]
                row["minus_attention"] = metrics.paired(losses, reference[f"attention__{s}"], pairs)
                row["minus_hand_rule"] = metrics.paired(losses, reference[f"salient_rule__{s}"], pairs)
                entry[which][s] = row
        out["arms"][arm] = entry
    return out


if __name__ == "__main__":
    result = combine(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
    for arm, entry in result["arms"].items():
        for which in ("last", "dev_selected"):
            print(f"{arm} seeds {entry['seeds']} {which}: " + ", ".join(
                f"{s} {row['mean']:.6f} ({row['minus_attention']['difference']:+.6f})" for s, row in entry[which].items()))
