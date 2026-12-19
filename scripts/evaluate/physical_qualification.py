from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/bounded_memory/environments/pusht"))
import pusht_cog_cue as sim
import pusht_cog_natural as natural

CLASSES = tuple(sim.COG_CLASSES)
METER = 512 / 96
BLOCK_CENTROID = (3600 * 15 + 2700 * 75) / 6300
PROTOCOL = "pusht-cog-v4-20261107"
DEV = ("train", "validation")


def arguments():
    p = argparse.ArgumentParser()
    for name in ("base", "work", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def dump(path, content):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel_pose(frame):
    r, g, b = np.moveaxis(frame.astype(np.int16), -1, 0)
    mask = (r < 215) & (r > 65) & (g > r + 3) & (b > g + 3) & (b - r < 75)
    row, col = np.nonzero(mask)
    if len(row) < 75:
        raise ValueError(f"unrecognized T block, {len(row)} pixels")
    z = (col + .5 + 1j * (row + .5)) * METER
    dz = z - z.mean()
    axis = np.angle(-np.mean(dz ** 2)) / 2
    branches = (np.angle(1j * np.mean(dz ** 3)) + 2 * np.pi * np.arange(3)) / 3
    theta = branches[np.cos(2 * (branches - axis)).argmax()]
    center = z.mean() + (60 - BLOCK_CENTROID) * 1j * np.exp(1j * theta)
    return np.array([center.real, center.imag, sim.wrap(theta)], np.float64)


def basis(angle):
    return np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])


def candidate_actions(frame, last_command, plan):
    x, y, angle = pixel_pose(frame)
    tangent, normal = basis(angle)
    bar = np.array([x, y]) - 60 * normal
    retreat = last_command - 28 * normal
    seq = []
    for off in plan["candidate_offsets_px"]:
        start = bar + tangent * off - 50 * normal
        path = np.vstack([np.linspace(last_command, retreat, 6)[1:],
                          np.linspace(retreat, start, 7)[1:], start,
                          start + 6 * np.arange(1, 21)[:, None] * normal])
        seq.append(path)
    commands = np.clip(np.stack(seq), 0, 512)
    assert commands.shape == (16, plan["action_steps"], 2)
    return commands


def score_turn(turn_degrees, violation, plan):
    targets = np.asarray(plan["goals_degrees"])
    error = np.abs((np.asarray(turn_degrees)[..., None] - targets + 180) % 360 - 180)
    return error, (error <= plan["tolerance_degrees"]) & ~np.asarray(violation)[..., None]


def state_gains(success):
    state = success.max(axis=-2).mean(axis=-2)
    pooled = success.mean(axis=-3).max(axis=-2)
    return state, pooled, state - pooled


def bootstrap(values, seed=12012):
    values = np.asarray(values, dtype=float)
    means = values.reshape(len(values), -1).mean(axis=1)
    rng = np.random.default_rng(seed)
    boot = means[rng.integers(0, len(values), (20000, len(values)))].mean(axis=1)
    return [float(means.mean()), *np.quantile(boot, [.025, .975]).tolist()]


def record_data(base, smoke=False):
    root = base / PROTOCOL
    rows = json.loads((root / "observation_index.json").read_text())["records"]
    rows = [r for r in rows if r["split"] in DEV]
    assert [sum(r["split"] == s for r in rows) for s in DEV] == [384, 96]
    if smoke:
        return [r for r in rows if r["family_id"].endswith("000")]
    return sorted(rows, key=lambda r: (DEV.index(r["split"]), r["id"]))


def restore(env, run, t):
    x, y, angle = run["pose"][t]
    sim.place(env, run["agent"][t], np.array([x, y]) + sim.rotate(sim.BLOCK_CENTER, angle), angle)
    env.agent.velocity = tuple(run["agent_velocity"][t])


def execute(env, path, angle):
    previous = np.asarray(env.agent.position)
    contacts, effort, violation = 0, 0., False
    for command in path:
        env.step(command)
        contacts += env.n_contact_points
        pos = np.asarray(env.agent.position)
        points = sim.keypoints(env)
        violation |= bool(((pos < 0) | (pos > 512)).any() or ((points < 0) | (points > 512)).any())
        effort += np.linalg.norm(pos - previous)
        previous = pos
    theta = env.block.angle
    center = np.asarray(env.block.position) + sim.rotate(sim.BLOCK_CENTER, theta)
    return np.asarray([*center, theta, np.degrees(sim.wrap(theta - angle)), effort, contacts, violation], dtype=float)


def collect_one(job):
    row, base, cache, plan = job
    root = base / PROTOCOL
    path = cache / (row["id"] + ".npz")
    diag = root / "evaluation_only"
    family = json.loads((diag / (row["family_id"] + "_checks.json")).read_text())
    label = json.loads((diag / (row["id"] + ".json")).read_text())["cog_class"]
    factual = CLASSES.index(label)
    q = row["query_frame"]
    spec = natural.FamilySpec(**family["spec"])
    archived = root / row["observations"]
    if sha(archived) != row["observations_sha256"]:
        raise ValueError("source archive checksum mismatch")
    with np.load(archived) as archive:
        rgb = archive["rgb"][:q+1]
        commands = archive["actions_absolute"][:q]
    run, actions, phase = natural.run_episode(spec, label)
    if not np.array_equal(run["rgb"][:q+1], rgb) or not np.array_equal(actions[:q].astype(np.float32), commands):
        raise ValueError(f"factual replay differs for {row['id']}")
    observed = np.asarray([pixel_pose(im) for im in rgb])
    poses = np.asarray([[*(np.array([x, y]) + sim.rotate(sim.BLOCK_CENTER, a)), sim.wrap(a)]
                        for x, y, a in run["pose"][:q+1]])
    paths = candidate_actions(rgb[-1], commands[-1], plan)
    branches = np.full((3, 16, 7), np.nan)
    drift = 0.
    matched = []
    for index, cog in enumerate(CLASSES):
        if row["split"] == "train" and index != factual:
            continue
        env = sim.make_env(sim.COG_CLASSES[cog])
        env.reset(seed=0)
        restore(env, run, q - 4)
        recent = np.asarray([env.step(a)[0] for a in actions[q-4:q]])
        if not np.array_equal(recent, rgb[-4:]):
            raise ValueError(f"recent pixel mismatch for {row['id']} {cog}")
        if not np.array_equal(candidate_actions(recent[-1], commands[-1], plan), paths):
            raise ValueError("candidate sets differ")
        matched.append(index)
        if index == factual:
            for a in actions[q:q+12]:
                env.step(a)
            drift = float(np.max(np.abs(sim.keypoints(env) - run["keypoints"][q+12])))
            if drift > 1.e-6:
                raise ValueError(f"counterfactual restoration error {drift}")
        env.get_obs = lambda: None
        for a, seq in enumerate(paths):
            restore(env, run, q)
            branches[index, a] = execute(env, seq, run["pose"][q, 2])
        restore(env, run, q)
        repeated = execute(env, paths[0], run["pose"][q, 2])
        if not np.allclose(repeated, branches[index, 0], rtol=0, atol=1.e-6):
            raise ValueError("restore depends on previous action")
        env.close()
    commands = commands.astype(float)
    requested = np.linalg.norm(np.diff(paths, axis=1, prepend=np.broadcast_to(commands[-1], (16, 1, 2))), axis=2).sum(1)
    errors, success = score_turn(branches[..., 3], branches[..., 6].astype(bool), plan)
    np.savez_compressed(path, observed=observed, commands=commands, poses=poses,
                        snapshot=np.r_[run["pose"][q], run["agent"][q], run["agent_velocity"][q]],
                        factual=factual, paths=paths, requested=requested, branches=branches, errors=errors,
                        success=success, matched=np.array(matched), replay=drift)
    return row["id"]


def summarize(rows, cache):
    val = [r for r in rows if r["split"] == "validation"]
    data = [dict(np.load(cache / (r["id"] + ".npz"))) for r in val]
    assert all(len(d["matched"]) == 3 for d in data)
    success = np.stack([d["success"] for d in data]).astype(float)
    assert success.shape == (len(val), 3, 16, 5)
    state, pooled, gain = state_gains(success)
    def summarize_by_family(v):
        return bootstrap(v.reshape(len(val)//3, -1))
    pose = np.concatenate([d["poses"] for d in data])
    obs = np.concatenate([d["observed"] for d in data])
    error = np.abs(np.degrees(sim.wrap(pose[:, 2] - obs[:, 2])))
    return dict(
        state_success=summarize_by_family(state), recent_shared_optimum=summarize_by_family(pooled),
        information_gain=summarize_by_family(gain), no_common_optimum=summarize_by_family(gain > 1.e-9),
        intervention_cases=len(val) * 5, recent_matches=len(val) * 3, restored_true_keypoint_error_px_max=max(float(d["replay"]) for d in data),
        state_gain_by_goal=gain.mean(0).tolist(), state_success_by_goal=state.mean(0).tolist(),
        rgb_angle_error_deg_quantiles=np.quantile(error, [.5, .9, .99]).tolist(),
        rgb_center_error_px_quantiles=np.quantile(np.linalg.norm(pose[:, :2] - obs[:, :2], axis=-1), [.5, .9, .99]).tolist(),
        factual_queries=len(rows), trajectories=len(rows)*16+len(val)*32,
        candidate_environment_steps=(len(rows)*16+len(val)*32)*32,
        replay_and_audit_steps=sum(r["frames"]-1+12 for r in rows)+(len(rows)+2*len(val))*36,
        query_cases=len(val), interventions_covered=1.0)


def main():
    args = arguments()
    start = time.perf_counter()
    sm = "smoke_" if args.smoke else ""
    plan = json.loads((args.out / "plan.json").read_text())
    rows = record_data(args.base, args.smoke)
    cache = args.work / (sm+"branches")
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(r, args.base, cache, plan) for r in rows]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, name in enumerate(pool.imap_unordered(collect_one, jobs), 1):
            if i % 24 == 0 or i == len(jobs):
                print(i, "of", len(jobs), name, round(time.perf_counter()-start, 2))
    result = summarize(rows, cache)
    result.update(plan_sha256=sha(args.out / "plan.json"), collector_sha256=sha(Path(__file__)),
                  job_id=os.getenv("SLURM_JOB_ID"), runtime_seconds=time.perf_counter()-start)
    dump(args.out/(sm+"state.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
