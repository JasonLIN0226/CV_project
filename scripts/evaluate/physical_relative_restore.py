"""Sensitivity of endpoint reproducibility to reset seed and branch order."""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from physical_relative import GOALS, N, ROOT, TOL, q, score, st
from physical_relative_feedback import make_env, restore


def measure(task):
    row, seed, reverse = task
    env = make_env(int(row["factual"]), seed)
    env.get_obs = lambda: None
    out = np.zeros((16, 7))
    try:
        for i in (reversed(range(16)) if reverse else range(16)):
            angle = restore(env, row)
            out[i] = q.execute(env, row["paths"][i], angle)
    finally:
        env.close()
    return out


def evaluate(response):
    joined = st.paired(response)
    pair = score(joined[:, 0, :, None], joined[:, 1, None, :, ::-1])[1]
    single = q.score_turn(response[..., 3], response[..., 6].astype(bool),
                          dict(goals_degrees=GOALS, tolerance_degrees=TOL))[1]
    return single, pair


def main():
    args = q.arguments()
    dest = args.base / "runs" / ROOT
    rows = st.data_and_tables(args)[0][N:]
    seeds = json.loads((args.out/"multi_families.json").read_text())["dev"]["seeds"]
    archived = np.stack([r["branches"][int(r["factual"])] for r in rows])
    single, pair = evaluate(archived)
    report = dict(job_id=os.environ["SLURM_JOB_ID"], code_sha256=q.sha(Path(__file__)),
                  starts=len(rows), commands=len(rows)*16, single_labels=single.size, pair_labels=pair.size,
                  fields=["x", "y", "theta", "turn", "effort", "contacts", "violation"], comparisons={})
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for use_seed in (False, True):
            for reverse in (False, True):
                key = ("original" if use_seed else "zero")+("_reverse" if reverse else "_forward")
                tasks = [(row, seeds[j//6] if use_seed else 0, reverse) for j, row in enumerate(rows)]
                values = np.stack(pool.map(measure, tasks))
                delta = np.abs(values-archived)
                one, two = evaluate(values)
                report["comparisons"][key] = dict(max_error=delta.max((0, 1)).tolist(),
                    changed_commands=int((delta.max(-1) >= 1.e-6).sum()),
                    single_changes=int((one != single).sum()), relative_changes=int((two != pair).sum()))
                print(key, report["comparisons"][key])
    q.dump(dest/"restore.json", report)


if __name__ == "__main__":
    main()
