"""Zero-shot, paired mass shift of the open-loop physical controls."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_friction as fr
import physical_friction_score as scoring
from physical_friction import q, multi
from physical_friction_score import fit

SCALES = {"nominal": 1., "interpolation": .5, "extrapolation": 1.25}
STATES = [(group, sign, mu) for group in SCALES for sign in (-1, 1) for mu in (.05, .85)]
STATES += [("anchor", 0, mu) for mu in (.05, .85)]
ARMS = ("recent", "streaming", "full", "coverage")


def env_for(index, seed):
    group, sign, mu = STATES[index]
    r = SCALES.get(group, 0.)
    env = q.sim.make_env((sign*40*r, 45-25*r))
    env.reset(seed=seed)
    for body, friction in ((env.agent, 1.), (env.block, mu)):
        for shape in body.shapes:
            shape.friction = friction
    return env


def collect(job):
    seed, library, root = job
    histories = []
    with patch.object(multi, "make_env", env_for):
        for i in range(14):
            d = multi.explore(seed, library, i)
            if d is None:
                return False
            histories.append(d)
    assert all(np.array_equal(d["rgb"][0], histories[0]["rgb"][0]) for d in histories)
    folder = root / str(seed)
    folder.mkdir(exist_ok=True)
    for i, d in enumerate(histories):
        np.savez_compressed(folder / f"history-{i}.npz", **d)
    return True


def replay(job):
    seed, i, root, plan = job
    folder = root / str(seed)
    with np.load(folder / f"history-{i}.npz") as z:
        d = dict(z)
    observed = np.stack([q.pixel_pose(frame) for frame in d["rgb"]])
    commands = d["commands"]
    paths = fr.menus(d["rgb"][-1], commands[-1], plan)[0]
    start = i//4*4
    states = range(start, min(start+4, 14))
    results = np.zeros((len(states), 16, 7))
    for k, j in enumerate(states):
        def execute(actions, render):
            env = env_for(j, seed)
            try:
                q.restore(env, d, -5)
                if not render:
                    env.get_obs = lambda: None
                images = [env.step(a)[0] for a in commands[-4:]]
                if render:
                    assert np.array_equal(np.stack(images), d["rgb"][-4:])
                    assert np.array_equal(fr.menus(images[-1], commands[-1], plan)[0], paths)
                actual = np.array([*env.block.position, env.block.angle, *env.agent.position, *env.agent.velocity])
                expected = np.r_[d["pose"][-1], d["agent"][-1], d["agent_velocity"][-1]]
                assert np.max(np.abs(actual-expected)) < 1e-6
                env.get_obs = lambda: None
                return q.execute(env, actions, d["pose"][-1, 2])
            finally:
                env.close()
        first = execute(paths[0], True)
        for a, seq in enumerate(paths):
            results[k, a] = execute(seq, False)
        assert np.max(np.abs(first-results[k, 0])) < 1e-6
    error, ok = q.score_turn(results[..., 3], results[..., 6] != 0, plan)
    np.savez_compressed(folder/f"out-{i}.npz", observed=observed, commands=commands,
                        branches=results, paths=paths, success=ok, errors=error, factual=i-start)


def features(data, arm):
    rng = np.random.default_rng(17)
    return np.stack([fit.features(d["observed"], d["commands"], arm, rng) for d in data])


def freeze(args):
    source = args.out.parent/"physical_friction_20261213"
    packet = json.loads((source/"development_fresh.json").read_text())
    assert packet["job"] == "26494788"
    assert q.sha(Path(fr.__file__)) == packet["files"]["physical_friction.py"]
    archive = args.work/source.name/"development_fresh"
    train = list(fr.load_rows(archive, packet["train"]["seeds"]))
    valid = list(fr.load_rows(archive, packet["dev"]["seeds"]))
    y = scoring.factual(train, "success")[:, 0].reshape(768, -1).astype(float)
    frozen = {}
    for arm in ARMS:
        x = features(train+valid, arm)
        fitted = []
        for seed in scoring.SEEDS:
            tree = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1., random_state=seed, n_jobs=1)
            tree.fit(x[:768], y)
            pred = tree.predict(x[768:]).reshape(-1, 16, 5)
            with np.load(archive/f"{arm}-oblique-{seed}.npz") as z:
                np.testing.assert_allclose(pred, z["values"], rtol=0., atol=1.e-12)
                np.testing.assert_array_equal(pred.argmax(1), z["actions"])
            fitted.append(tree)
        frozen[arm] = fitted
        print("reproduced", arm, flush=True)
    return frozen


def score(models, root, seeds):
    panels, grouped = {}, {}
    for group in (*SCALES, "anchor"):
        which = [i for i, state in enumerate(STATES) if state[0] == group]
        cases = []
        for seed in seeds:
            for i in which:
                with np.load(root/str(seed)/f"out-{i}.npz") as z:
                    cases.append(dict(z))
        def reshape(v):
            return v.reshape(len(seeds), len(which), 5, -1).astype(float)
        truth = np.stack([d["success"][int(d["factual"])] for d in cases]).astype(float)
        state, common, gain = q.state_gains(np.stack([d["success"] for d in cases]).astype(float))
        best = reshape(truth.max(1))
        scores = {}
        choices = {}
        for arm, trees in models.items():
            x = features(cases, arm)
            ids = np.stack([model.predict(x).reshape(-1, 16, 5).argmax(1) for model in trees])
            choices[arm] = ids
            scores[arm] = reshape(np.stack([scoring.gather(truth, a) for a in ids], -1))
        np.savez_compressed(root/f"{group}.npz", **choices)
        scores["full-recent"] = scores["full"]-scores["recent"]
        scores["full-streaming"] = scores["full"]-scores["streaming"]
        scores.update({arm+"_regret": best-scores[arm] for arm in ARMS})
        scores.update(ceiling=best, state=reshape(state), shared=reshape(common), state_gain=reshape(gain),
                      no_common=reshape(gain > 1e-9))
        panels[group] = {k:q.bootstrap(v) for k,v in scores.items()}
        grouped[group] = scores
        print(group, panels[group]["full-streaming"], panels[group]["state_gain"])
    for group in ("interpolation", "extrapolation"):
        panels[group+"-nominal"] = {k:q.bootstrap(v-grouped["nominal"][k]) for k,v in grouped[group].items()}
    return panels


def main():
    args = q.arguments()
    start = time.perf_counter()
    job = os.environ["SLURM_JOB_ID"]
    root = args.work/args.out.name/job
    root.mkdir(exist_ok=False, parents=True)
    plan = json.loads((args.out.parent/"physical_qualification_20261212/plan.json").read_text())
    library = q.natural.probe_pool(json.loads((args.base/"pusht_cog_probe_library_v3.json").read_text()))
    frozen = freeze(args)
    manifest = dict(job=job, code=q.sha(Path(__file__)), design=q.sha(args.out/"protocol.md"),
                    models_reproduced=12, decisions_checked=12*192*5, states=STATES, fit_s=time.perf_counter()-start)
    with mp.get_context("fork").Pool(args.workers) as pool:
        seeds, rejected, current = [], [], 2026931000
        while len(seeds) < 32:
            n = min(args.workers, 32-len(seeds))
            selected = range(current, current+n)
            assert selected.stop <= 2026931999
            ok = pool.map(collect, [(s,library,root) for s in selected])
            for s, accept in zip(selected, ok):
                (seeds if accept else rejected).append(s)
            current += n
            print("valid", len(seeds), "rejected", len(rejected))
        manifest.update(seeds=seeds, rejected=rejected)
        q.dump(args.out/"families.json", manifest)
        jobs = [(s, i, root, plan) for s in seeds for i in range(14)]
        for n, _ in enumerate(pool.imap(replay, jobs), 1):
            if n % 32 == 0:
                print("branches", n, len(jobs), round(time.perf_counter()-start))
    manifest["scores"] = score(frozen, root, seeds)
    manifest.update(elapsed=time.perf_counter()-start, intervention_cases=32*(12*4+2*2))
    q.dump(args.out/"transfer.json", manifest)


if __name__ == "__main__":
    main()
