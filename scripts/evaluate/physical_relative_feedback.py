"""Separate visual feedback replay on the 16 paired development commands."""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from physical_qualification_multi import make_env
from physical_relative import GOALS, IDS, N, ROOT, q, score, st


def restore(env, row):
    x, y, angle, ax, ay, vx, vy = row["snapshot"]
    q.sim.place(env, (ax, ay), np.array([x, y]) + q.sim.rotate(q.sim.BLOCK_CENTER, angle), angle)
    env.agent.velocity = (vx, vy)
    return angle


def body_state(env):
    return np.array([*env.agent.position, *env.agent.velocity, *env.block.position,
                     *env.block.velocity, env.block.angle, env.block.angular_velocity])


def archive_start(row, skip):
    env = make_env(int(row["factual"]), row["seed"])
    q.restore(env, row["prefix"], -5)
    for cmd in row["commands"][-4:]:
        env.step(cmd)
    q.execute(env, row["paths"][0], row["snapshot"][2])
    for path in row["paths"][:skip]:
        q.restore(env, row["prefix"], -1)
        q.execute(env, path, row["snapshot"][2])
    return env


def visible(row):
    env = archive_start(row, 0)
    measured = np.zeros((IDS, 32))
    trace = np.empty((IDS, 32, 10))
    terminal = np.empty((IDS, 7))
    absent = 0
    try:
        for i, path in enumerate(row["paths"]):
            q.restore(env, row["prefix"], -1)
            frames = []
            original = env.step
            def tracked(cmd):
                result = original(cmd)
                frames.append((result[0], body_state(env)))
                return result
            env.step = tracked
            terminal[i] = q.execute(env, path, row["snapshot"][2])
            env.step = original
            for t, (frame, state) in enumerate(frames, 1):
                trace[i, t-1] = state
                if t < 32:
                    try:
                        heading = q.pixel_pose(frame)[2]
                    except ValueError:
                        absent += 1
                        measured[i, t] = measured[i, t-1]
                    else:
                        measured[i, t] = np.degrees(q.sim.wrap(heading - row["observed"][-1, 2]))
    finally:
        env.close()
    delta = np.abs(terminal-row["branches"][int(row["factual"])]).max(axis=0)
    assert delta.max() < 1.e-6, (row["seed"], row["factual"], delta)
    return measured, absent, trace, delta


def corrected(task):
    row, cuts, trace = task
    env = make_env(int(row["factual"]), row["seed"])
    env.get_obs = lambda: None
    out = np.full((IDS, 33, 8), np.nan)
    mismatch = []
    def traced(instance, commands, angle):
        original = instance.step
        states = []
        def tracked(cmd):
            result = original(cmd)
            states.append(body_state(instance))
            return result
        instance.step = tracked
        result = q.execute(instance, commands, angle)
        instance.step = original
        return result, np.stack(states)

    try:
        for i, path in enumerate(row["paths"]):
            direction = (path[-1]-path[-2])/6.
            for cut in np.unique(np.append(cuts[i], 32)):
                angle = restore(env, row)
                commands = path.copy()
                last = path[cut-1] if cut else row["commands"][-1]
                commands[cut:] = np.clip(last-50*direction, 0., 512.)
                outcome, states = traced(env, commands, angle)
                if not np.array_equal(states[:cut], trace[i, :cut]):
                    mismatch.append((i, int(cut)))
                    replay = archive_start(row, i)
                    try:
                        q.restore(replay, row["prefix"], -1)
                        outcome, states = traced(replay, commands, angle)
                        np.testing.assert_array_equal(states[:cut], trace[i, :cut])
                    finally:
                        replay.close()
                out[i, cut, :7] = outcome
                travel = np.diff(commands, axis=0, prepend=row["commands"][-1:])
                out[i, cut, 7] = np.linalg.norm(travel, axis=1).sum()
    finally:
        env.close()
    error = np.abs(out[:, 32, :7]-row["branches"][int(row["factual"])]).max()
    assert error < 1.e-6, error
    return out, error, mismatch


def stop_clocks(trace):
    turn = trace[:, 0, :, None] - trace[:, 1, None, :, ::-1]
    err = (turn[..., None]-GOALS+180) % 360-180
    crossing = np.sign(GOALS) * err
    stop = (np.abs(err) <= 2.) | ((crossing > 0.) & (crossing < 60.))
    clocks = np.where(stop.any(-2), stop.argmax(-2), 32)
    assert (clocks[..., 2] == 0).all()
    return clocks


def paired_clocks(clocks):
    a = clocks.transpose(0, 1, 3, 2, 4)
    b = clocks[:, :, :, ::-1].transpose(0, 2, 3, 1, 4)
    return np.stack([a, b], axis=1).reshape(-1, IDS, 30)


def metrics(outcomes, clocks):
    family, qa, qb, aid, goal = np.indices(clocks.shape)
    a = outcomes[family, 0, qa, aid, clocks]
    b = outcomes[family, 1, qb, IDS-1-aid, clocks]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    err, ok = score(a, b)
    extract = lambda x: np.take_along_axis(x, goal[..., None], axis=-1)[..., 0]
    return dict(success=extract(ok), degrees=extract(err),
                violation=(a[..., 6] > 0) | (b[..., 6] > 0), contacts=a[..., 5]+b[..., 5],
                travel_px=a[..., 4]+b[..., 4], requested_px=a[..., 7]+b[..., 7], stop_clock=clocks)


def main():
    args = q.arguments()
    dest = args.base / "runs" / ROOT
    raw = args.work.parent / ROOT
    assert json.loads((dest/"screen.json").read_text())["status"] == "E3_continue"
    rows = st.data_and_tables(args)[0][N:]
    assert len(rows) == 192
    seeds = json.loads((args.out/"multi_families.json").read_text())["dev"]["seeds"]
    for j, row in enumerate(rows):
        row["seed"] = seeds[j//6]
        with np.load(args.work/"multi"/str(row["seed"])/f"prefix-{j%6}.npz") as f:
            row["prefix"] = {k:f[k] for k in ("pose", "agent", "agent_velocity")}
        np.testing.assert_array_equal(row["snapshot"], np.r_[row["prefix"]["pose"][-1],
                                      row["prefix"]["agent"][-1], row["prefix"]["agent_velocity"][-1]])
    start = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        obs, missing, traces, delta = zip(*pool.map(visible, rows, chunksize=1))
        np.savez_compressed(raw/"archive_trace.npz", measurements=np.stack(obs), states=np.stack(traces))
        clocks = stop_clocks(st.paired(np.stack(obs)))
        midway = time.perf_counter()
        print("Visible trace seconds", midway-start, "missing headings", sum(missing))
        outcomes, drift, mismatches = zip(*pool.map(corrected, zip(rows, paired_clocks(clocks), traces),
                                                   chunksize=1))
    arrays = st.paired(np.stack(outcomes))
    measures = metrics(arrays, clocks)
    np.savez_compressed(raw/"feedback.npz", **measures)
    np.savez_compressed(raw/"feedback_paths.npz", visible=np.stack(obs), endpoints=arrays)
    report = dict(job_id=os.environ["SLURM_JOB_ID"], code_sha256=q.sha(Path(__file__)),
                  e3_plan_sha256=q.sha(dest/"e3_plan.md"), table_sha256=q.sha(raw/"feedback.npz"),
                  path_sha256=q.sha(raw/"feedback_paths.npz"), max_restore_error=float(max(drift)),
                  missing_rgb_headings=int(sum(missing)), full_length_checks=len(rows)*IDS,
                  archived_trace_error=float(np.max(delta)), fallback_count=sum(map(len, mismatches)),
                  unique_station_rollouts=int(np.isfinite(arrays[..., 0]).sum()),
                  factual_command_ceiling=q.bootstrap(measures["success"].max(-2)),
                  visible_s=midway-start, correction_s=time.perf_counter()-midway)
    q.dump(dest/"feedback.json", report)
    print(report)


if __name__ == "__main__":
    main()
