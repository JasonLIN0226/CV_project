from __future__ import annotations

from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q
import pusht_cog_coherent as v2
import pusht_cog_matched as v3

HIDDEN = [(c, k) for c in q.CLASSES for k in (1., 1.8)]


def scene(seed, library):
    spec = q.natural.sample_family(seed, library)
    rng = np.random.default_rng(seed+100000)
    spec = replace(spec, start_center=tuple(rng.uniform(231., 281., 2)), gap_steps=int(rng.integers(12, 27)))
    lateral = rng.choice(["sideL", "sideR"])
    probes = [v3.Probe(**spec.probe),
              v3.Probe("top", rng.uniform(-50, 50), rng.uniform(-.3, .3), rng.uniform(30, 45)),
              v3.Probe(lateral, rng.uniform(6, 24), rng.uniform(-.25, .25), rng.uniform(38, 60))]
    rng.shuffle(probes)
    holds = rng.integers(1, 18, 3)
    return spec, probes, holds


def make_env(index, seed):
    cog, scale = HIDDEN[index]
    env = q.sim.make_env(q.sim.COG_CLASSES[cog])
    env.reset(seed=seed)
    env.block.moment *= scale
    return env


def explore(seed, library, index):
    spec, probes, holds = scene(seed, library)
    env = make_env(index, seed)
    p0 = v3.probe_actions(spec, probes[0])[0]
    q.sim.place(env, p0, spec.start_center, spec.start_angle)
    actions, images, x, a, v, contact, windows = [], [], [], [], [], [], []

    def save():
        x.append(np.array([*env.block.position, env.block.angle]))
        a.append(np.asarray(env.agent.position))
        v.append(np.asarray(env.agent.velocity))
        contact.append(env.n_contact_points)

    def move(seq):
        for cmd in seq:
            if np.any((cmd < 20) | (cmd > 492)):
                return False
            images.append(env.step(cmd)[0])
            actions.append(cmd)
            save()
            shape = q.sim.keypoints(env)
            if np.any((shape < 20) | (shape > 492)) or np.any((a[-1] < 0) | (a[-1] > 512)):
                return False
        return True
    try:
        images.append(env.get_obs())
        save()
        for i, (probe, wait) in enumerate(zip(probes, holds)):
            if i:
                obs = q.pixel_pose(images[-1])
                spec = replace(spec, start_center=tuple(obs[:2]), start_angle=obs[2],
                               pusher_angle=float(np.arctan2(*(actions[-1]-obs[:2])[::-1])))
            p0, seq, stages = v3.probe_actions(spec, probe)
            if i and not move(v2.transit_path(actions[-1], p0, spec.start_center, 14)):
                return None
            if not move([p0]*int(wait)):
                return None
            window = [len(actions)+stages.index("probe")+1, len(actions)+len(seq)]
            windows.append(window)
            if not move(seq):
                return None
        obs = q.pixel_pose(images[-1])
        gap, stages = q.natural.after_probe_actions(spec, actions[-1], obs[:2], obs[2])
        if not move(gap[:stages.index("test")]):
            return None
        if np.any(contact[-8:]) or np.max(np.abs(np.diff(x[-8:], axis=0))) > 1e-7:
            return None
        return dict(rgb=np.stack(images), pose=np.array(x), agent=np.array(a),
                    agent_velocity=np.array(v), commands=np.array(actions),
                    contact=np.array(contact), windows=np.array(windows))
    finally:
        env.close()


def collect_family(job):
    seed, library, folder = job
    folder = folder / str(seed)
    folder.mkdir(exist_ok=True)
    data = []
    for i in range(len(HIDDEN)):
        record = explore(seed, library, i)
        if record is None:
            return False
        data.append(record)
    assert all(np.array_equal(d["rgb"][0], data[0]["rgb"][0]) for d in data)
    for i, record in enumerate(data):
        np.savez_compressed(folder/f"prefix-{i}.npz", **record)
    return True


def replay(job):
    seed, index, split, work, plan = job
    folder = work / str(seed)
    with np.load(folder/f"prefix-{index}.npz") as z:
        d = dict(z)
    obs = np.stack([q.pixel_pose(im) for im in d["rgb"]])
    actions = d["commands"]
    paths = q.candidate_actions(d["rgb"][-1], actions[-1], plan)
    labels = np.full((len(HIDDEN), 16, 7), np.nan)
    scores = np.zeros((len(HIDDEN), 16, len(plan["goals_degrees"])), dtype=bool)
    maxerr = 0.
    for i in (range(len(HIDDEN)) if split == "dev" else [index]):
        env = make_env(i, seed)
        q.restore(env, d, -5)
        recent = np.stack([env.step(a)[0] for a in actions[-4:]])
        assert np.array_equal(recent, d["rgb"][-4:])
        assert np.array_equal(q.candidate_actions(recent[-1], actions[-1], plan), paths)
        env.get_obs = lambda: None
        prior = q.execute(env, paths[0], d["pose"][-1, 2])
        for j, path in enumerate(paths):
            q.restore(env, d, -1)
            labels[i, j] = q.execute(env, path, d["pose"][-1, 2])
        maxerr = max(maxerr, float(np.max(np.abs(prior-labels[i, 0]))))
        assert maxerr < 1.e-6, maxerr
        scores[i] = q.score_turn(labels[i, :, 3], labels[i, :, 6].astype(bool), plan)[1]
        env.close()
    requested = np.linalg.norm(np.diff(paths, axis=1, prepend=np.broadcast_to(actions[-1], (16, 1, 2))), axis=2).sum(1)
    errors = q.score_turn(labels[..., 3], labels[..., 6].astype(bool), plan)[0]
    np.savez_compressed(folder/f"query-{index}.npz", observed=obs, commands=actions, paths=paths, requested=requested,
                        errors=errors, success=scores, branches=labels, factual=index, maxerr=maxerr,
                        snapshot=np.r_[d["pose"][-1], d["agent"][-1], d["agent_velocity"][-1]])
    return maxerr, scores, len(actions), [int(np.any(d["contact"][i:j+1])) for i, j in d["windows"]]


def main():
    args = q.arguments()
    plan = json.loads((args.out/"plan.json").read_text())
    start = time.perf_counter()
    tag = "multi_smoke" if args.smoke else "multi"
    work = args.work / tag
    work.mkdir(exist_ok=True)
    library = q.natural.probe_pool(json.loads((args.base/"pusht_cog_probe_library_v3.json").read_text()))
    manifest = {}
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for split, first, n in [("train", 2026291000, 128), ("dev", 2026295000, 32)]:
            if args.smoke:
                n = 1
            seeds, rejected, offset = [], [], 0
            while len(seeds) < n:
                count = min(args.workers, n-len(seeds))
                ids = list(range(first+offset, first+offset+count))
                assert offset + count < 3500
                accepts = pool.map(collect_family, [(seed, library, work) for seed in ids])
                for seed, keep in zip(ids, accepts):
                    (seeds if keep else rejected).append(seed)
                offset += count
                print(split, len(seeds), "accepted", len(rejected), "rejected", round(time.perf_counter()-start, 2))
            manifest[split] = dict(seeds=seeds, rejected=rejected)
        manifest["source"] = q.sha(Path(__file__))
        manifest["plan_sha256"] = q.sha(args.out/"multi_plan.json")
        manifest["job_id"] = os.environ["SLURM_JOB_ID"]
        q.dump(args.out/f"{tag}_families.json", manifest)
        for split in ("train", "dev"):
            jobs = [(s, i, split, work, plan) for s in manifest[split]["seeds"] for i in range(len(HIDDEN))]
            result = []
            for k, r in enumerate(pool.imap(replay, jobs), 1):
                result.append(r)
                if k % 48 == 0:
                    print(split, k, len(jobs), round(time.perf_counter()-start, 2))
            if split == "train":
                continue
            states = np.stack([r[1] for r in result]).astype(float)
            state, shared, gain = q.state_gains(states)
            def boot(v):
                return q.bootstrap(v.reshape(-1, 6, 5))
            summary = dict(state=boot(state), shared=boot(shared), gain=boot(gain),
                           no_common=boot(gain > 1e-9), by_goal=gain.mean(0).tolist(),
                           max_restore_drift=max(r[0] for r in result), query_coverage=len(result),
                           mean_contact_bouts=float(np.mean([sum(r[3]) for r in result])),
                           recent_matches=len(result)*len(HIDDEN), elapsed_s=time.perf_counter()-start,
                           command_sequences=16*(len(manifest["train"]["seeds"])*6+len(result)*6),
                           job_id=manifest["job_id"])
            q.dump(args.out/f"{tag}_state.json", summary)
            print(summary)


if __name__ == "__main__":
    main()
