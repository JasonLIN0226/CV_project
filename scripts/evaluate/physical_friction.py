"""Development screen for contact friction under matched restored PushT states."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q
import physical_qualification_multi as multi
import physical_qualification_marginal as marginal

STATES = [(c, mu) for c in q.CLASSES for mu in (.05, .85)]
MENUS = ("oblique", "straight")


def make_env(index, seed):
    cog, friction = STATES[index]
    env = q.sim.make_env(q.sim.COG_CLASSES[cog])
    env.reset(seed=seed)
    for body, mu in ((env.agent, 1.), (env.block, friction)):
        assert body.shapes
        for shape in body.shapes:
            shape.friction = mu
    return env


def menus(frame, last_command, plan):
    x, y, angle = q.pixel_pose(frame)
    tangent, normal = q.basis(angle)
    bar = np.array([x, y]) - 60 * normal
    retreat = last_command - 28 * normal
    paths = []
    for offset in np.linspace(-48., 48., 8):
        for slope in (-.45, .45):
            start = bar + tangent * (offset - 35 * slope) - 50 * normal
            direction = (normal + slope * tangent) / np.hypot(1., slope)
            paths.append(np.vstack([np.linspace(last_command, retreat, 6)[1:],
                                    np.linspace(retreat, start, 7)[1:], start,
                                    start + 6 * np.arange(1, 21)[:, None] * direction]))
    return np.stack([np.clip(paths, 0., 512.), q.candidate_actions(frame, last_command, plan)])


def collect(job):
    seed, library, directory = job
    episodes = []
    # Each worker has a separate process. Preserve the archived exploration script.
    with patch.object(multi, "make_env", make_env):
        for i in range(len(STATES)):
            d = multi.explore(seed, library, i)
            if d is None:
                return False
            episodes.append(d)
    assert all(np.array_equal(d["rgb"][0], episodes[0]["rgb"][0]) for d in episodes)
    path = directory / str(seed)
    path.mkdir(exist_ok=True)
    for i, d in enumerate(episodes):
        np.savez_compressed(path / f"history-{i}.npz", **d)
    return True


def branch(job):
    seed, factual, dev, directory, plan, history = job
    path = directory / str(seed)
    path.mkdir(exist_ok=True)
    with np.load(history / str(seed) / f"history-{factual}.npz") as z:
        d = dict(z)
    obs = np.stack([q.pixel_pose(im) for im in d["rgb"]])
    commands = d["commands"]
    plans = menus(d["rgb"][-1], commands[-1], plan)
    assert plans.shape == (2, 16, 32, 2)
    outcomes = np.full((2, 6, 16, 7), np.nan)
    maxerr = 0.
    for i in (range(6) if dev else [factual]):
        def fresh(actions, render):
            env = make_env(i, seed)
            try:
                q.restore(env, d, -5)
                if not render:
                    env.get_obs = lambda: None
                images = [env.step(a)[0] for a in commands[-4:]]
                if render:
                    assert np.array_equal(np.stack(images), d["rgb"][-4:])
                    assert np.array_equal(menus(images[-1], commands[-1], plan), plans)
                actual = np.array([*env.block.position, env.block.angle, *env.agent.position, *env.agent.velocity])
                expected = np.r_[d["pose"][-1], d["agent"][-1], d["agent_velocity"][-1]]
                assert np.max(np.abs(actual - expected)) < 1e-6, (seed, factual, i, actual - expected)
                env.get_obs = lambda: None
                return q.execute(env, actions, d["pose"][-1, 2])
            finally:
                env.close()
        prior = fresh(plans[0, 0], True)
        for k, paths in enumerate(plans):
            for j, actions in enumerate(paths):
                outcomes[k, i, j] = fresh(actions, False)
        maxerr = max(maxerr, float(np.max(np.abs(prior - outcomes[0, i, 0]))))
        assert maxerr < 1e-6, (seed, factual, i, prior, outcomes[0, i, 0], maxerr)
    initial = np.broadcast_to(commands[-1], (2, 16, 1, 2))
    effort = np.linalg.norm(np.diff(plans, axis=2, prepend=initial), axis=-1).sum(-1)
    errors, success = q.score_turn(outcomes[..., 3], outcomes[..., 6] != 0, plan)
    np.savez_compressed(path / f"result-{factual}.npz", observed=obs, commands=commands,
                        factual=factual, success=success, errors=errors, branches=outcomes,
                        requested=effort, paths=plans, maxerr=maxerr)
    return maxerr, sum(int(np.any(d["contact"][a:b+1])) for a, b in d["windows"])


def load_rows(directory, seeds):
    for seed in seeds:
        for i in range(6):
            with np.load(directory / str(seed) / f"result-{i}.npz") as z:
                row = dict(z)
            assert row["factual"] == i and np.isfinite(row["branches"][:, i]).all()
            yield row


def physical_value(rows, menu):
    sliced = [{k: d[k][menu] for k in ("requested", "branches", "success")} |
              {k: d[k] for k in ("commands", "factual")} for d in rows]
    out = marginal.describe(sliced, 6)
    values = np.stack([d["success"] for d in sliced]).astype(float)
    best, shared, gain = q.state_gains(values)
    out.update(state=q.bootstrap(best.reshape(-1, 6, 5)), common=q.bootstrap(shared.reshape(-1, 6, 5)),
               no_shared_optimum=q.bootstrap((gain > 1e-9).reshape(-1, 6, 5)))
    return {k.replace("inertia", "friction"): v for k, v in out.items()}


def config(args):
    tag = "smoke_fresh" if args.smoke else "development_fresh"
    return args.work / tag, args.out / (tag + ".json")


def main():
    args = q.arguments()
    t0 = time.perf_counter()
    directory, output = config(args)
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = args.out.parent / "physical_qualification_20261212/plan.json"
    plan = json.loads(plan_path.read_text())
    original = "smoke" if args.smoke else "development"
    history = args.work / original
    if not history.is_dir():
        history = args.work / f"{original}_reconstructed"
        history.mkdir(exist_ok=True)
    manifest = args.out / f"{original}.families.json"
    previous = json.loads(manifest.read_text())
    assert previous["job"] == ("26494273" if args.smoke else "26494326")
    runs = {"train": (2026921000, 128), "dev": (2026925000, 32)}
    if args.smoke:
        runs = {"train": (2026910000, 1), "dev": (2026915000, 1)}
    info = dict(job=os.environ["SLURM_JOB_ID"], states=STATES,
                files={p.name: q.sha(p) for p in (Path(__file__), Path(q.__file__), Path(multi.__file__),
                       Path(marginal.__file__), plan_path, args.out / "protocol.md")})
    info["history_manifest"] = q.sha(manifest)
    for name, digest in previous["files"].items():
        if name != Path(__file__).name:
            assert info["files"][name] == digest
    with mp.get_context("fork").Pool(args.workers) as pool:
        for split, (start, n) in runs.items():
            info[split] = previous[split]
            seeds, rejected = info[split]["seeds"], info[split]["rejected"]
            assert len(seeds) == n and seeds == sorted(seeds)
            assert sorted(seeds + rejected) == list(range(start, start + n + len(rejected)))
            if history.name.endswith("_reconstructed"):
                library = q.natural.probe_pool(json.loads((args.base / "pusht_cog_probe_library_v3.json").read_text()))
                ids = sorted(seeds + rejected)
                keep = pool.map(collect, [(s, library, history) for s in ids])
                assert [s for s, ok in zip(ids, keep) if ok] == seeds
        q.dump(output.with_suffix(".families.json"), info)
        for split in runs:
            jobs = [(s, i, split == "dev", directory, plan, history) for s in info[split]["seeds"] for i in range(6)]
            results = []
            for count, result in enumerate(pool.imap(branch, jobs), 1):
                results.append(result)
                if count % 48 == 0:
                    print(split, count, len(jobs), round(time.perf_counter()-t0))
            info[split].update(maxerr=max(r[0] for r in results),
                               mean_probes_with_contact=float(np.mean([r[1] for r in results])),
                               scenarios=len(jobs) * (6 if split == "dev" else 1))
    dev = list(load_rows(directory, info["dev"]["seeds"]))
    info["menus"] = {k: physical_value(dev, j) for j, k in enumerate(MENUS)}
    info["seconds"] = time.perf_counter() - t0
    q.dump(output, info)
    print("Finished", output)


if __name__ == "__main__":
    main()
