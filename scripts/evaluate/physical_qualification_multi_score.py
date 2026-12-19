from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q
import physical_qualification_controls as ctl
import physical_qualification_score as fit
import physical_qualification_multi as multi


def events(poses, actions):
    look = 14
    ds = poses[look:] - poses[:-look]
    speed = np.linalg.norm(ds[:, :2], axis=1)+40*np.abs(q.sim.wrap(ds[:, 2]))
    out = list(fit.temporal_features(poses, actions)[0])
    for _ in range(3):
        i = int(np.argmax(speed))
        end = i+look
        mat = q.basis(poses[i, 2])
        start = poses[i, :2]
        travel = mat @ (poses[end, :2] - start)
        turn = q.sim.wrap(poses[end, 2]-poses[i, 2])
        command = (actions[i:end]-start)@mat.T
        out.extend([*travel, turn, *command[0], *command[-1], *command.mean(0), *command.std(0),
                    *travel*turn, np.arctan2(travel[1], travel[0])])
        speed[max(0, i-23):i+24] = -np.inf
    return np.array(out)


def get_features(data, arm, seed):
    rng = np.random.default_rng(seed)
    if arm == "events":
        return np.stack([events(d["observed"], d["commands"]) for d in data])
    return np.stack([fit.features(d["observed"], d["commands"], arm, rng) for d in data])


def summarize(ids, table, errors, sib):
    y = np.stack([ctl.action_scores(table, a) for a in ids], axis=-1)
    e = np.stack([ctl.action_scores(errors, a) for a in ids], axis=-1)
    y = y.reshape(-1, sib, 5, len(ids))
    return y, dict(success=q.bootstrap(y), by_seed=y.mean((0, 1, 2)).tolist(),
                   error=q.bootstrap(e.reshape(len(y), -1)),
                   success_inertia=[q.bootstrap(y[:, i::2]) for i in range(2)])


def score(args, data, plan, labels, cut, seeds, directory):
    errors = np.stack([d["errors"][int(d["factual"])] for d in data])
    scores, metrics, diagnostics, choices = {}, {}, {}, {}
    sib = len(multi.HIDDEN)
    for arm in (*fit.ARMS, "events"):
        t = time.perf_counter()
        choices[arm] = []
        xx = get_features(data, arm, 17)
        pred_stats = []
        for seed in seeds:
            if arm == "random":
                xx = get_features(data, arm, seed)
            learner = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1., random_state=seed, n_jobs=args.workers)
            learner.fit(xx[:cut], labels[:cut].reshape(cut, -1))
            predictions = learner.predict(xx[cut:]).reshape(-1, 16, 5)
            chosen = predictions.argmax(1)
            choices[arm].append(chosen)
            np.savez_compressed(directory/f"pred_{arm}_{seed}.npz", ids=chosen, predictions=predictions)
            if arm in ("recent", "full", "events"):
                labs = np.array([int(d["factual"]) for d in data])
                targets = np.stack([labs//2, labs%2], axis=1)
                classifier = ExtraTreesClassifier(n_estimators=192, min_samples_leaf=2, max_features=1., random_state=seed, n_jobs=args.workers)
                classifier.fit(xx[:cut], targets[:cut])
                pred_stats.append(classifier.predict(xx[cut:]) == targets[cut:])
        if pred_stats:
            acc = np.stack(pred_stats, axis=-1).reshape(-1, sib, 2, len(seeds))
            diagnostics[arm] = dict(cog=q.bootstrap(acc[:, :, 0]), inertia=q.bootstrap(acc[:, :, 1]))
        scores[arm], metrics[arm] = summarize(choices[arm], labels[cut:], errors[cut:], sib)
        metrics[arm].update(seconds=time.perf_counter()-t, persistent_bytes=fit.BYTES.get(arm))
        print(arm, metrics[arm])
    gain = scores["full"] - scores["recent"]
    packet = dict(metrics=metrics, state=q.bootstrap(labels[cut:].max(1).reshape(-1, sib, 5)),
                  paired={a+"-recent": q.bootstrap(v-scores["recent"]) for a, v in scores.items() if a != "recent"},
                  by_inertia=[q.bootstrap(gain[:, i::2]) for i in range(2)],
                  full_minus_fixed=q.bootstrap(scores["full"]-scores["fixed"]),
                  diagnostics=diagnostics, seeds=seeds, job_id=os.environ["SLURM_JOB_ID"], code_sha256=q.sha(Path(__file__)),
                  protocol_sha256=q.sha(args.out/"multi_reader_plan.json"))
    q.dump(args.out/"multi_decisions.json", packet)
    return choices, float(gain.mean())


def controls(args, data, plan, labels, cut, seeds, directory, choices):
    sib = len(multi.HIDDEN)
    use = {arm: choices[arm] for arm in ("recent", "zero", "full", "streaming")}
    rules = {}
    for seed in seeds:
        picks, rules[seed] = ctl.pooled_controls(data, labels, seed, args.workers, siblings=sib)
        picks["gru"] = ctl.recurrent(data, labels, seed, directory, cut)
        for arm, selection in picks.items():
            use.setdefault(arm, []).append(selection)
        np.savez_compressed(directory/f"selection_{seed}.npz", **picks)
        print("controls", seed, rules[seed])
    record = dict(job_id=os.environ["SLURM_JOB_ID"], rules=rules, open_loop=ctl.stats(labels[cut:], use, sib))
    q.dump(args.out/"multi_controls_open.json", record)
    jobs = []
    for i, d in enumerate(data[cut:]):
        combos = sorted({(int(a), int(g)) for arr in use.values() for trial in arr for g, a in enumerate(trial[i])})
        jobs.append((dict(d, multi=True), plan, combos))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        feedback = pool.map(ctl.reactive, jobs)
    table = np.array([x[0] for x in feedback])
    np.save(directory/"reactive.npy", table)
    record.update(feedback=ctl.stats(table, use, sib), unique_action_goals=sum(x[1] for x in feedback),
                  early_stop_count=sum(x[2] for x in feedback), feedback_steps=32*sum(x[1] for x in feedback))
    q.dump(args.out/"multi_controls.json", record)


def main():
    args = q.arguments()
    plan = json.loads((args.out/"plan.json").read_text())
    dev = json.loads((args.out/"multi_families.json").read_text())
    state = json.loads((args.out/"multi_state.json").read_text())
    work = args.work/"multi"
    seeds = [17, 29, 43]
    data = []
    for split in ("train", "dev"):
        for seed in dev[split]["seeds"]:
            for i in range(len(multi.HIDDEN)):
                with np.load(work/str(seed)/f"query-{i}.npz") as raw:
                    data.append(dict(raw))
    cut = len(dev["train"]["seeds"]) * len(multi.HIDDEN)
    assert cut == 768 and len(data) == 960
    labels = np.stack([d["success"][int(d["factual"])] for d in data]).astype(float)
    if (args.out/"multi_decisions.json").exists():
        previous = json.loads((args.out/"multi_decisions.json").read_text())
        assert previous["protocol_sha256"] == q.sha(args.out/"multi_reader_plan.json")
        choices = {arm: [np.load(work/f"pred_{arm}_{seed}.npz")["ids"] for seed in seeds] for arm in fit.ARMS}
        checked = {arm: np.stack([ctl.action_scores(labels[cut:], a) for a in ids]).mean() for arm, ids in choices.items()}
        assert all(np.isclose(value, previous["metrics"][arm]["success"][0]) for arm, value in checked.items())
        gain = checked["full"]-checked["recent"]
    else:
        choices, gain = score(args, data, plan, labels, cut, seeds, work)
    if min(gain, state["gain"][0]) >= .15:
        controls(args, data, plan, labels, cut, seeds, work, choices)
    else:
        print("F1 gain below 0.15, skipping E3", gain, state["gain"][0])


if __name__ == "__main__":
    main()
