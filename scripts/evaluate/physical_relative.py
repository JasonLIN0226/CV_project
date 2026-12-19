"""Development-only F1 and a necessary E3 condition for a shared mirrored command."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import physical_qualification as q
import physical_qualification_stations as st


ROOT = "physical_relative_20261213"
IDS = 16
GOALS = np.array([-30, -15, 0, 15, 30])
TOL = 4
N = st.TRAIN
SEEDS = st.SEEDS
SIZE = dict(recent=0, full=None, streaming=64, half=64, compact=64,
            **{arm: 48 + 2 * (8 if arm == "random" else 4 if arm in
               ("visual_contact", "turn", "move", "joint") else 0) for arm in st.SINGLE})


def score(left, right):
    diff = left[..., 3] - right[..., 3]
    bad = (left[..., 6] > 0) | (right[..., 6] > 0)
    return q.score_turn(diff, bad, dict(goals_degrees=GOALS, tolerance_degrees=TOL))


def interventions(branches):
    a = branches[:, 0, :, None, :, None]
    b = branches[:, 1, None, :, None, :, ::-1]
    success = score(a, b)[1].reshape(len(a), 6, 6, 36, IDS, len(GOALS))
    state, common, gain = q.state_gains(success.astype(float))
    optimal = success == success.max(-2, keepdims=True)
    conflict = ~optimal.all(-3).any(-2)
    assert np.array_equal(conflict, gain > 1.e-12)
    return dict(state=q.bootstrap(state), common=q.bootstrap(common), gain=q.bootstrap(gain),
                no_common_optimum=q.bootstrap(conflict), by_goal_gain=gain.mean((0, 1, 2)).tolist(),
                geometry_pairs=len(a) * 36, alternatives_per_pair=36)


def factual_metrics(outcomes, requests):
    a, b = outcomes[:, 0, :, None], outcomes[:, 1, None, :, ::-1]
    err, ok = score(a, b)
    return dict(success=ok, degrees=err, violation=((a[..., 6] > 0) | (b[..., 6] > 0))[..., None],
                contacts=(a[..., 5]+b[..., 5])[..., None], travel_px=(a[..., 4]+b[..., 4])[..., None],
                requested_px=(requests[:, 0, :, None]+requests[:, 1, None, :, ::-1])[..., None])


def station_inputs(rows, arm, seed):
    rng = np.random.default_rng(seed)
    if arm == "compact":
        return np.stack([st.streamed(d["observed"], d["commands"], True) for d in rows])
    if arm in st.SINGLE:
        return np.stack([st.recorded(d, arm, rng) for d in rows])
    return np.stack([st.inputs(d, arm) for d in rows])


def fit(xx, labels, seed, workers):
    train = xx[:len(labels)]
    z = np.deg2rad(labels[..., 3])
    y = np.stack([np.sin(z), np.cos(z), labels[..., 6]], axis=-1)
    forest = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1.,
                                 n_jobs=workers, random_state=seed)
    forest.fit(train, y.reshape(len(train), -1))
    return forest, y


def weights(forest, train, query):
    out = np.zeros((len(query), len(train)))
    for tree, src, dest in zip(forest.estimators_, forest.apply(train).T, forest.apply(query).T):
        same = src[None, :] == dest[:, None]
        count = tree.tree_.n_node_samples[dest]
        assert np.array_equal(same.sum(1), count)
        out += same / count[:, None]
    out /= len(forest.estimators_)
    assert np.allclose(out.sum(1), 1.)
    return out


def weighted_planner(w, train):
    """Integrate exactly by sorting B's valid turns on three copies of the circle."""
    w = st.paired(w)
    wa, wb = w[:, 0], w[:, 1].reshape(-1, len(train))
    probs = np.zeros((*wa.shape[:2], 6, IDS, len(GOALS)))
    for i in range(IDS):
        a, b = train[:, i], train[:, IDS-1-i]
        ia, ib = np.flatnonzero(a[:, 6] == 0), np.flatnonzero(b[:, 6] == 0)
        if not len(ia) or not len(ib):
            continue
        ib = ib[b[ib, 3].argsort()]
        turns = (b[ib, 3][None, :] + np.array([-360., 0., 360.])[:, None]).ravel()
        starts = a[ia, 3, None] - GOALS
        lo = np.searchsorted(turns, starts-TOL, side="left")
        hi = np.searchsorted(turns, starts+TOL, side="right")
        cumul = np.pad(wb[:, np.tile(ib, 3)].cumsum(1), ((0, 0), (1, 0)))
        mass = (cumul[:, hi] - cumul[:, lo]).reshape(len(wa), 6, len(ia), len(GOALS))
        probs[..., i, :] = np.einsum("fai,fbig->fabg", wa[..., ia], mass)
    assert np.isfinite(probs).all() and probs.min() >= -1.e-10 and probs.max() <= 1+1.e-10
    return (probs >= probs.max(-2, keepdims=True)-1.e-12).argmax(-2), probs


def compact_planner(means):
    turns = np.rad2deg(np.arctan2(means[..., 0], means[..., 1]))
    cache = st.paired(np.where(means[..., 2] >= .5, 512., turns).astype(np.float16))
    assert cache[0, :, 0].nbytes == 64 and np.isfinite(cache).all()
    a, b = cache[:, 0, :, None].astype(float), cache[:, 1, None, :, ::-1].astype(float)
    error = np.abs(((a-b)[..., None]-GOALS+180) % 360-180)
    error[((a == 512.) | (b == 512.))] = np.inf
    return error.argmin(-2)


def self_check():
    rng = np.random.default_rng(12012)
    labels = np.zeros((37, IDS, 7))
    labels[..., 3] = rng.uniform(-180, 180, labels.shape[:2])
    labels[:4, :, 3] = np.array([-180., -176., 175., 179.])[:, None]
    labels[..., 6] = rng.binomial(1, .25, labels.shape[:2])
    labels[:, 1, 6] = 1.
    w = rng.dirichlet(np.ones(len(labels)), size=24)
    _, predicted = weighted_planner(w, labels)
    pair = st.paired(w)
    truth = score(labels[:, None], labels[None, :, ::-1])[1]
    direct = np.einsum("fai,fbj,ijug->fabug", pair[:, 0], pair[:, 1], truth, optimize=True)
    np.testing.assert_allclose(predicted, direct, rtol=0., atol=1.e-12)


def measure(choices, metrics):
    out = {}
    for key, v in metrics.items():
        raw = np.broadcast_to(v, metrics["success"].shape)
        selected = np.stack([np.take_along_axis(raw, ids[..., None, :], axis=-2).squeeze(-2)
                             for ids in choices], axis=-1).astype(float)
        out[key] = q.bootstrap(selected)
        if key == "success":
            success = selected
    out.update(nonzero=q.bootstrap(success[..., [0, 1, 3, 4], :]),
               by_goal=success.mean((0, 1, 2, 4)).tolist(), by_seed=success.mean((0, 1, 2, 3)).tolist(),
               by_pair=success.mean((1, 2, 3, 4)).tolist())
    return success, out


def evaluate(rows, arm, labels, workers):
    timings = []
    choices = []
    fixed = None
    for seed in SEEDS:
        start = time.perf_counter()
        if fixed is None or arm == "random":
            fixed = station_inputs(rows, arm, seed)
        xx = fixed
        split = len(labels)
        t1 = time.perf_counter()
        forest, y = fit(xx, labels, seed, workers)
        t2 = time.perf_counter()
        if arm == "compact":
            means = forest.predict(xx[split:]).reshape(-1, IDS, 3)
            ids = compact_planner(means)
        else:
            w = weights(forest, xx[:split], xx[split:])
            ids, _ = weighted_planner(w, labels)
        t3 = time.perf_counter()
        if arm != "compact":
            np.testing.assert_allclose(w @ y.reshape(split, -1), forest.predict(xx[split:]), atol=1.e-10)
        timings.append([t1-start, t2-t1, t3-t2])
        choices.append(ids)
    return np.stack(choices), timings


def main():
    args = q.arguments()
    dest = args.base / "runs" / ROOT
    raw = args.work.parent / ROOT
    raw.mkdir(exist_ok=True)
    self_check()
    rows, plan, *_ = st.data_and_tables(args)
    assert np.array_equal(plan["goals_degrees"], GOALS) and plan["tolerance_degrees"] == TOL
    assert np.allclose(plan["candidate_offsets_px"], -np.array(plan["candidate_offsets_px"])[::-1])
    proof = json.loads((args.out / "multi_state.json").read_text())
    assert proof["query_coverage"] == 192 and proof["recent_matches"] == 1152
    assert proof["max_restore_drift"] < 1.e-6 and max(r["maxerr"] for r in rows) < 1.e-6
    assert all(r["paths"].shape == (16, 32, 2) for r in rows)
    branches = np.stack([r["branches"] for r in rows])
    factual = branches[np.arange(len(rows)), np.arange(len(rows)) % 6]
    observations = [{k: d[k] for k in ("observed", "commands")} for d in rows]
    requests = st.paired(np.stack([r["requested"] for r in rows[N:]]))
    metrics = factual_metrics(st.paired(factual[N:]), requests)
    ceiling = metrics["success"].max(-2)[..., None]
    hashes = {p.name: q.sha(p) for p in [dest/"plan.md", Path(__file__), Path(st.__file__),
              Path(st.fit.__file__), Path(q.__file__), args.out/"multi_families.json",
              args.out/"multi_state.json", args.out/"multi_plan.json", args.out/"plan.json"]}
    report = dict(job_id=os.environ["SLURM_JOB_ID"], hashes=hashes, seeds=SEEDS, train_pairs=N//12,
                  dev_pairs=len(ceiling), goals=GOALS.tolist(), intervention=interventions(st.paired(branches[N:])),
                  timings_columns=["feature_s_all_rows_cached_after_first", "fit_s", "predict_plan_s_all_dev"],
                  factual_ceiling=q.bootstrap(ceiling), by_arm={}, status="F1_running")
    print("Intervention", report["intervention"], "factual ceiling", report["factual_ceiling"])
    scored = {}
    actions = {}
    def run(arm):
        ids, timing = evaluate(observations, arm, factual[:N], args.workers)
        v, info = measure(ids, metrics)
        assert np.all(v <= ceiling)
        scored[arm], actions[arm] = v, ids
        info.update(ceiling_minus=q.bootstrap(ceiling-v), historical_bytes=SIZE[arm], timing=timing)
        report["by_arm"][arm] = info
        print(arm, "success", info["success"], "ceiling minus", info["ceiling_minus"])

    for arm in ("recent", "full"):
        run(arm)
    gain = q.bootstrap(scored["full"] - scored["recent"])
    passed = min(gain[0], report["intervention"]["gain"][0]) >= .15
    report.update(full_minus_recent=gain, f1_pass=passed, status="E3_early_running" if passed else "F1_failed")
    q.dump(dest/"f1.json", report)
    print("F1", gain, passed)
    if passed:
        for arm in ("streaming", "half", "compact", *st.SINGLE):
            run(arm)
        best = max((k for k in scored if k != "full"), key=lambda k: scored[k].mean())
        gap = q.bootstrap(ceiling-scored[best])
        report.update(strongest_simple=best, ceiling_minus_best=gap,
                      status="E3_early_failed" if gap[0] < .10 else "E3_continue")
        print("E3", best, gap)
    np.savez_compressed(raw/"actions.npz", **actions)
    np.savez_compressed(raw/"measures.npz", **metrics)
    report["action_sha256"] = q.sha(raw/"actions.npz")
    report["measure_sha256"] = q.sha(raw/"measures.npz")
    q.dump(dest/"screen.json", report)
    print(report["status"])


if __name__ == "__main__":
    main()
