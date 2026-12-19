from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q


def describe(rows, count):
    requested = np.stack([d["requested"] for d in rows])
    outcomes = np.stack([d["branches"] for d in rows])
    success = np.stack([d["success"] for d in rows]).astype(float)
    assert np.isfinite(outcomes).all()
    factual = np.stack([m[int(d["factual"])] for m, d in zip(success, rows)])
    def boot(v):
        return q.bootstrap(v.reshape(-1, count, 5))
    table = success.reshape(len(rows), 3, count//3, 16, 5)
    all_state = table.max(axis=3).mean((1, 2))
    neither = table.mean((1, 2)).max(1)
    center = table.mean(2).max(2).mean(1)
    inertia = table.mean(1).max(2).mean(1)
    held_state = factual.max(axis=1)
    by_inertia = outcomes.reshape(len(rows), 3, count//3, 16, 7)[..., 3]
    return dict(cases=len(rows), siblings=count, all_gain=boot(all_state-neither),
                cog_only_gain=boot(center-neither), inertia_only_gain=boot(inertia-neither),
                inertia_given_cog=boot(all_state-center), cog_given_inertia=boot(all_state-inertia),
                inertia_turn_change_deg_mean=float(np.ptp(by_inertia, axis=2).mean()),
                factual_ceiling=boot(held_state),
                success_by_goal=held_state.mean(0).tolist(),
                mean_command_effort_px=float(requested.mean()),
                mean_executed_effort_px=float(outcomes[..., 4].mean()),
                mean_contacts=float(outcomes[..., 5].mean()),
                violation_rate=float(outcomes[..., 6].mean()),
                query_clock_range=[int(fn([len(d["commands"]) for d in rows])) for fn in (min, max)])


def goal_slices(work, rows):
    stopped = np.load(work/"reactive.npy")
    recorded = np.stack([d["success"][int(d["factual"])] for d in rows]).astype(float)
    policies = [dict(np.load(work/f"choices_{seed}.npz")) for seed in (17, 29, 43)]
    results = {}
    for name, table in (("open", recorded), ("feedback", stopped)):
        values = {}
        for arm in ("recent", "full", "fixed", "causal", "hindsight", "streaming"):
            y = np.stack([np.take_along_axis(table, p[arm][:, None, :], axis=1).squeeze(1) for p in policies], axis=-1)
            assert np.isfinite(y).all()
            values[arm] = y.reshape(-1, 3, 5, 3)
        values["full-recent"] = values["full"]-values["recent"]
        results[name] = {k: {"by_goal": v.mean((0, 1, 3)).tolist(), "without_zero": q.bootstrap(v[:, :, [0, 1, 3, 4]])}
                         for k, v in values.items()}
    return results


def main():
    args = q.arguments()
    rows = [d for d in q.record_data(args.base) if d["split"] == "validation"]
    one = [dict(np.load(args.work/"branches"/(d["id"]+".npz"))) for d in rows]
    families = json.loads((args.out/"multi_families.json").read_text())
    many = [dict(np.load(args.work/"multi"/str(s)/f"query-{i}.npz"))
            for s in families["dev"]["seeds"] for i in range(6)]
    payload = dict(single=describe(one, 3), multi=describe(many, 6), job_id=os.environ["SLURM_JOB_ID"],
                   v4_nonzero_goals=goal_slices(args.work, one))
    checks = json.loads((args.out/"state.json").read_text())["information_gain"]
    assert np.allclose(payload["single"]["all_gain"], checks)
    checks = json.loads((args.out/"multi_state.json").read_text())["gain"]
    assert np.allclose(payload["multi"]["all_gain"], checks)
    q.dump(args.out/"marginal_values.json", payload)
    print(payload)


if __name__ == "__main__":
    main()
