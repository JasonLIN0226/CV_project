"""Development-only PushT probe of the decision value of contact restitution."""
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
import physical_friction as screen

q, multi = screen.q, screen.multi
MENUS, menus = screen.MENUS, screen.menus
config, load_rows = screen.config, screen.load_rows
STATES = [(cog, e) for cog in q.CLASSES for e in (0., .8)]
SMOKE = {"train": (2026940000, 1), "dev": (2026940500, 1)}
DEVELOPMENT = {"train": (2026941000, 128), "dev": (2026945000, 32)}


def mechanics(env):
    return dict(block_mass=env.block.mass, block_moment=env.block.moment,
                cog_xy=list(env.block.center_of_gravity), damping=env.space.damping,
                block_friction=sorted(s.friction for s in env.block.shapes),
                agent_friction=sorted(s.friction for s in env.agent.shapes))


def make_env(index, seed):
    cog, e = STATES[index]
    env = q.sim.make_env(q.sim.COG_CLASSES[cog])
    env.reset(seed=seed)
    defaults = mechanics(env)
    for body, elasticity in ((env.agent, 1.), (env.block, e)):
        assert body.shapes
        for shape in body.shapes:
            shape.elasticity = elasticity
    assert mechanics(env) == defaults
    assert all(a.elasticity*b.elasticity == e for a in env.agent.shapes for b in env.block.shapes)
    return env


def verify_contacts():
    """Measure the solver's contact coefficients outside all family trajectories."""
    records = []
    for i, (cog, e) in enumerate(STATES):
        env = make_env(i, 1472)
        try:
            params = mechanics(env)
            assert tuple(params["cog_xy"]) == q.sim.COG_CLASSES[cog]
            if i % 2:
                assert params == records[-1]["defaults"]
            q.sim.place(env, [256., 174.], [256., 250.], 0.)
            env.agent.velocity = (0., 120.)
            observed = []

            def contact(arbiter):
                if any(s.body is env.block for s in arbiter.shapes):
                    observed.append((arbiter.restitution, arbiter.friction))

            for _ in range(10):
                env.space.step(env.dt)
                env.agent.each_arbiter(contact)
                if observed:
                    break
            assert observed, (cog, e, "no pusher contact")
            products = {a.friction*b.friction for a in env.agent.shapes for b in env.block.shapes}
            assert all(actual == e and mu in products for actual, mu in observed), observed
            records.append(dict(cog=cog, restitution=observed[0][0], contact_friction=observed[0][1],
                                defaults=params))
        finally:
            env.close()
    return records


def collect(job):
    with patch.object(screen, "STATES", STATES), patch.object(screen, "make_env", make_env):
        return screen.collect(job)


def branch(job):
    with patch.object(screen, "make_env", make_env):
        return screen.branch(job)


def physical_value(rows, menu):
    return {k.replace("friction", "restitution"): v for k, v in screen.physical_value(rows, menu).items()}


def select(pool, workers, library, directory, start, n, stop):
    seeds, rejected = [], []
    cursor = start
    while len(seeds) < n:
        batch = min(workers, n-len(seeds), stop-cursor)
        if batch <= 0:
            raise ValueError(f"No more candidate seeds in [{start}, {stop})")
        ids = range(cursor, cursor+batch)
        accepted = pool.map(collect, [(s, library, directory) for s in ids])
        for seed, ok in zip(ids, accepted):
            (seeds if ok else rejected).append(seed)
        cursor += batch
    assert sorted(seeds+rejected) == list(range(start, cursor))
    return dict(seeds=seeds, rejected=rejected)


def main():
    args = q.arguments()
    if not __debug__:
        raise RuntimeError("Restoration checks require Python assertions")
    t0 = time.perf_counter()
    directory, output = config(args)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix(".families.json")
    plan_path = args.out.parent / "physical_qualification_20261212/plan.json"
    library_path = args.base / "pusht_cog_probe_library_v3.json"
    sources = (__file__, screen.__file__, q.__file__, multi.__file__, screen.marginal.__file__,
               q.sim.__file__, q.natural.__file__, multi.v2.__file__, multi.v3.__file__,
               args.out / "protocol.md", plan_path, library_path)
    files = {Path(p).name: q.sha(Path(p)) for p in sources}
    info = dict(job=os.environ["SLURM_JOB_ID"], states=STATES, files=files)
    if not args.smoke:
        smoke = args.out / "smoke_fresh.json"
        prior = json.loads(smoke.read_text())
        assert prior["files"] == files and set(prior["menus"]) == set(MENUS)
        assert all(len(prior[s]["seeds"]) == 1 and prior[s]["maxerr"] < 1e-6 for s in SMOKE)
        info["smoke_sha256"] = q.sha(smoke)
    plan = json.loads(plan_path.read_text())
    library = q.natural.probe_pool(json.loads(library_path.read_text()))
    runs = SMOKE if args.smoke else DEVELOPMENT
    limits = {"train": runs["dev"][0], "dev": DEVELOPMENT["train"][0] if args.smoke else 2026949000}
    with mp.get_context("fork").Pool(args.workers) as pool:
        info["contact_checks"] = pool.apply(verify_contacts)
        for split, (start, n) in runs.items():
            info[split] = select(pool, args.workers, library, directory, start, n, limits[split])
            print(split, n, "eligible,", len(info[split]["rejected"]), "rejected")
        assert not set(info["train"]["seeds"]) & set(info["dev"]["seeds"])
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            assert all(previous[s] == info[s] for s in runs)
        else:
            q.dump(manifest, info)
        info["history_manifest"] = q.sha(manifest)
        for split in runs:
            dev = split == "dev"
            jobs = [(s, i, dev, directory, plan, directory)
                    for s in info[split]["seeds"] for i in range(len(STATES))]
            results = []
            for count, result in enumerate(pool.imap(branch, jobs), 1):
                results.append(result)
                if count % 48 == 0:
                    print(split, count, len(jobs), round(time.perf_counter()-t0))
            info[split].update(maxerr=max(r[0] for r in results),
                               mean_probes_with_contact=float(np.mean([r[1] for r in results])),
                               scenarios=len(jobs) * (len(STATES) if dev else 1))
    rows = list(load_rows(directory, info["dev"]["seeds"]))
    info["menus"] = {name: physical_value(rows, i) for i, name in enumerate(MENUS)}
    info["seconds"] = time.perf_counter()-t0
    q.dump(output, info)
    print("Finished", output)


if __name__ == "__main__":
    main()
