"""Development-only late-target replay of two independent physical stations."""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q
import physical_qualification_controls as ctl
import physical_qualification_score as fit


SEEDS = (17, 29, 43)
TRAIN = 128 * 6
INNER = 96 * 6
SINGLE = ("fixed0", "fixed19", "fixed80", "fifo", "random", "coverage", "visual_contact", "turn", "move", "joint")
DOUBLE = ("double_fixed", "double_fifo", "double_coverage", "double_visual_contact")


def paired(x):
    """Group adjacent independent stations without counting other-station replays twice."""
    return x.reshape(-1, 2, 6, *x.shape[1:])


def data_and_tables(args):
    families = json.loads((args.out / "multi_families.json").read_text())
    assert not set(families["train"]["seeds"]) & set(families["dev"]["seeds"])
    rows, full = [], []
    for split in ("train", "dev"):
        for s in families[split]["seeds"]:
            for j in range(6):
                with np.load(args.work / "multi" / str(s) / f"query-{j}.npz") as raw:
                    d = dict(raw)
                assert int(d["factual"]) == j
                assert len(d["observed"]) == 1 + len(d["commands"])
                rows.append(d)
                full.append(d["branches"])
    assert len(rows) == TRAIN + 32 * 6
    full = np.stack(full)
    factual = full[np.arange(len(full)), np.arange(len(full)) % 6]
    assert np.isfinite(factual).all() and np.isfinite(full[TRAIN:]).all()
    plan = json.loads((args.out / "plan.json").read_text())
    plan.update(tolerance_degrees=4, feedback_tolerance=2)
    err, ok = q.score_turn(factual[..., 3], factual[..., 6].astype(bool), plan)
    relaxed = np.stack([d["success"][int(d["factual"])] for d in rows])
    assert np.array_equal(relaxed, (err <= 8) & ~factual[..., 6, None].astype(bool))
    hidden = full[TRAIN:]
    do = q.score_turn(hidden[..., 3], hidden[..., 6].astype(bool), plan)[1].astype(float)
    return rows, plan, ok.astype(float), err[TRAIN:], relaxed[TRAIN:].astype(float), do


def streamed(p, a, half):
    # A dedicated register per station. Scale large products before casting to float16.
    h = np.zeros(16 if half else 8, np.float16 if half else np.float32)
    h[:3] = p[0]
    for i in range(1, len(p)-4):
        r = q.basis(p[i-1, 2])
        trans = r @ (p[i, :2] - p[i-1, :2])
        turn = q.sim.wrap(p[i, 2]-p[i-1, 2])
        h[3:6] += [*trans, turn]
        h[6:8] += turn*trans
        if half:
            offset = r @ (a[i-1]-p[i-1, :2])
            motion = np.linalg.norm(trans)+40*abs(turn)
            h[8:11] += [*np.abs(trans), abs(turn)]
            h[11:13] += offset*motion/256
            h[13:15] += offset*turn
            h[15] += motion
    assert h.nbytes == 32 and np.isfinite(h).all()
    return h


def inputs(d, arm):
    p, a = d["observed"], d["commands"]
    if arm in ("recent", "full", "zero"):
        return fit.features(p, a, arm, None)
    h = streamed(p, a, arm == "half").astype(float)
    first = np.r_[q.basis(h[2]) @ (p[-1, :2]-h[:2]), q.sim.wrap(p[-1, 2]-h[2])]
    if arm == "half":
        h[11:15] /= h[15] + 1.e-6
    return np.r_[fit.temporal_features(p, a)[0], first, h[3:]]


def standalone(data, labels, arm, workers):
    xx = np.stack([inputs(d, arm) for d in data])
    res, seconds = [], []
    for seed in SEEDS:
        reg = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1., n_jobs=workers, random_state=seed)
        start = time.perf_counter()
        reg.fit(xx[:TRAIN], labels[:TRAIN].reshape(TRAIN, -1))
        pred = time.perf_counter()
        ids = reg.predict(xx[TRAIN:]).reshape(-1, 16, 5).argmax(1)
        seconds.append([pred-start, time.perf_counter()-pred])
        res.append(ids)
    return res, seconds


def values(labels, choices):
    scores = {}
    for arm, ids in choices.items():
        scores[arm] = paired(np.stack([ctl.action_scores(labels, sel) for sel in ids], axis=-1))
        assert np.isfinite(scores[arm]).all()
    return scores


def describe(scores):
    return {arm: dict(success=q.bootstrap(v), nonzero=q.bootstrap(v[..., [0, 1, 3, 4], :]),
                      by_target=v.mean((0, 2, 3, 4)).tolist(), by_seed=v.mean((0, 1, 2, 3)).tolist())
            for arm, v in scores.items()}


def f1(args, data, labels, do, dest):
    choices, timings = {}, {}
    for arm in ("full", "recent"):
        choices[arm], timings[arm] = standalone(data, labels, arm, args.workers)
        print("F1", arm, timings[arm])
    scores = values(labels[TRAIN:], choices)
    state, common, diff = q.state_gains(do)
    gain = q.bootstrap(scores["full"]-scores["recent"])
    facts = labels[TRAIN:].max(1)
    summary = dict(by_arm=describe(scores), full_minus_recent=gain,
                   intervention_state=q.bootstrap(paired(state)), intervention_common=q.bootstrap(paired(common)),
                   intervention_gain=q.bootstrap(paired(diff)), factual_ceiling=q.bootstrap(paired(facts)),
                   wall_seconds_fit_predict=timings, job_id=os.environ["SLURM_JOB_ID"],
                   plan_sha256=q.sha(args.out/"stations_plan.json"), code_sha256=q.sha(Path(__file__)),
                   source_sha256=q.sha(args.out/"multi_families.json"))
    summary["pass"] = min(gain[0], summary["intervention_gain"][0]) >= .15
    q.dump(args.out/"stations_f1.json", summary)
    np.savez_compressed(dest/"stations_f1.npz", **choices)
    return choices, summary
def slots(p, a, arm, rng):
    n = len(p)-4
    if arm == "empty":
        return np.empty((0, 6), dtype=np.float32)
    if arm in DOUBLE:
        return fit.frame_pair(p, a, arm[len("double_"):], rng)
    if arm.startswith("fixed"):
        idx = int(arm[5:])
    elif arm == "fifo":
        idx = n-1
    elif arm == "coverage":
        idx = 1
        for i in range(2, n):
            if i == 2*idx:
                idx = i
    elif arm == "random":
        idx = 0
        state = int(rng.integers(1, 2**63))
        for i in range(1, n):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            if state * (i+1) < (1 << 64):
                idx = i
    else:
        best = np.float32(-1)
        idx = 0
        for i in range(1, n):
            dist = np.linalg.norm(p[i, :2]-p[i-1, :2])
            rot = abs(q.sim.wrap(p[i, 2]-p[i-1, 2]))
            score = np.float32({"turn": rot, "move": dist, "joint": rot*dist,
                                "visual_contact": dist + 50*rot}[arm])
            if score > best:
                best, idx = score, i
    assert 0 <= idx < n
    cmd = a[idx-1] if idx else (256, 256)
    return np.array([[*p[idx], *cmd, idx]], dtype=np.float32)


def recorded(d, arm, rng):
    p, a = d["observed"], d["commands"]
    h = slots(p, a, arm, rng)
    assert h.nbytes <= 48 and h.dtype == np.float32
    feats = np.zeros((2, 7))
    for j, item in enumerate(h):
        r = q.basis(item[2])
        feats[j] = np.r_[1., r @ (p[-1, :2]-item[:2]), q.sim.wrap(p[-1, 2]-item[2]),
                         r @ (item[3:5]-item[:2]), item[5]]
    return np.r_[fit.temporal_features(p, a)[0], feats.ravel()]


def menu(pred):
    stations = np.arange(len(pred["empty"])) // 6 % 2
    out = {arm: pred[arm] for arm in SINGLE}
    for arm in DOUBLE:
        for i in (0, 1):
            name = "global_fifo" if i == 1 and arm == "double_fifo" else f"{arm}_{'AB'[i]}"
            out[name] = np.where((stations == i)[:, None], pred[arm], pred["empty"])
    return out


def reference(xs, labels, seed, workers):
    names = tuple(xs)
    x = np.stack(list(xs.values()))
    def predict(start, end):
        return menu(dict(zip(names, ctl.fit_pooled(x, labels, start, end, seed, workers))))
    train_menu = predict(INNER, TRAIN)
    held = predict(TRAIN, len(labels))
    names = tuple(held)
    assert names == tuple(train_menu)
    scores = np.stack([paired(ctl.action_scores(labels[INNER:TRAIN], a)) for a in train_menu.values()])
    causal = names[scores.mean((1, 2, 3, 4)).argmax()]
    hindsight = np.array(names)[scores.mean((1, 3)).argmax(0)]
    informed = np.empty_like(held[causal])
    for i in (0, 1):
        mask = np.arange(len(informed)) // 6 % 2 == i
        for j in range(5):
            informed[mask, j] = held[hindsight[i, j]][mask, j]
    return dict(**held, causal=held[causal], hindsight=informed), dict(causal=causal, hindsight=hindsight.tolist())


def compare(scores, ceiling=None):
    simple = ("recent", "zero", *SINGLE, "global_fifo", "streaming", "gru", "half")
    best = max(simple, key=lambda k: scores[k].mean())
    g = scores["full"] - scores["recent"]
    recovered = scores["causal"] - scores["recent"]
    source = {"full-recent": g, "causal-recent": recovered, "causal-best": scores["causal"] - scores[best],
              "hindsight-causal": scores["hindsight"] - scores["causal"], "recovery_minus_70pct_gain": recovered-.7*g}
    if ceiling is not None:
        target = paired(ceiling)[..., None]
        for arm in scores:
            assert np.all(target >= scores[arm])
        source["ceiling-best"] = target-scores[best]
    return dict(by_arm=describe(scores), strongest_simple=best,
                paired={k: q.bootstrap(v) for k, v in source.items()},
                recovery=float(recovered.mean()/g.mean()) if g.mean() > 0 else None)


def e3(args, rows, labels, err, relaxed, choices, dest):
    timings, rules = {}, {}
    for arm in ("zero", "streaming", "half"):
        choices[arm], timings[arm] = standalone(rows, labels, arm, args.workers)
    xs = {}
    for seed in SEEDS:
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        for arm in ("empty", *SINGLE, *DOUBLE):
            if arm not in xs or arm == "random":
                xs[arm] = np.stack([recorded(d, arm, rng) for d in rows])
        inputs_done = time.perf_counter()
        control, rules[seed] = reference(xs, labels, seed, args.workers)
        tree_done = time.perf_counter()
        control["gru"] = ctl.recurrent(rows, labels, seed, dest, split=TRAIN, width=8, exclude_recent=4)
        for k, idx in control.items():
            choices.setdefault(k, []).append(idx)
        timings[str(seed)] = [inputs_done-start, tree_done-inputs_done, time.perf_counter()-tree_done]
        print("E3", seed, rules[seed], timings[str(seed)])
    strict = values(labels[TRAIN:], choices)
    report = dict(open_loop=compare(strict, labels[TRAIN:].max(1)), relaxed_same_choices=compare(values(relaxed, choices), relaxed.max(1)),
                  mean_abs_err={k: q.bootstrap(v) for k, v in values(err, choices).items()},
                  menu_choices=rules, seeds=SEEDS, n_paired_families=16, timings_s=timings,
                  job_id=os.environ["SLURM_JOB_ID"], plan_sha256=q.sha(args.out/"stations_plan.json"),
                  source_sha256={Path(f).name: q.sha(Path(f)) for f in (__file__, ctl.__file__, fit.__file__, q.__file__)})
    np.savez_compressed(dest/"stations_choices.npz", **choices)
    q.dump(args.out/"stations_open.json", report)
    return report


def feedback(args, rows, plan, choices, dest, report):
    jobs = []
    for i, d in enumerate(rows[TRAIN:]):
        pairs = sorted({(int(a), int(g)) for arr in choices.values() for seed in arr for g, a in enumerate(seed[i])})
        jobs.append((dict(d, multi=True), plan, pairs))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        outcomes = pool.map(ctl.reactive, jobs)
    table = np.stack([v[0] for v in outcomes])
    np.save(dest/"stations_reactive.npy", table)
    report.update(feedback=compare(values(table, choices)), feedback_steps=32*sum(v[1] for v in outcomes),
                  early_stops=sum(v[2] for v in outcomes), unique_pairs=sum(v[1] for v in outcomes),
                  feedback_job_id=os.environ["SLURM_JOB_ID"])
    q.dump(args.out/"stations.json", report)


def main():
    args = q.arguments()
    dest = args.work / "stations"
    dest.mkdir(exist_ok=True)
    rows, plan, labels, err, relaxed, do = data_and_tables(args)
    if (args.out/"stations_open.json").exists():
        report = json.loads((args.out/"stations_open.json").read_text())
        assert report["plan_sha256"] == q.sha(args.out/"stations_plan.json")
        with np.load(dest/"stations_choices.npz") as f:
            choices = dict(f)
        assert compare(values(labels[TRAIN:], choices), labels[TRAIN:].max(1)) == report["open_loop"]
    else:
        choices, result = f1(args, rows, labels, do, dest)
        if not result["pass"]:
            print("F1 failed, stopping before E3")
            return
        report = e3(args, rows, labels, err, relaxed, choices, dest)
    feedback(args, rows, plan, choices, dest, report)


if __name__ == "__main__":
    main()
