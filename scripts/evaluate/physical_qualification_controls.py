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
import physical_qualification_score as fit

PAIR_RULES = ("fifo", "fixed", "random", "coverage", "visual_contact", "turn", "move", "joint", "moment")


def retained(poses, actions, arm, rng):
    if arm in PAIR_RULES[:5]:
        return fit.frame_pair(poses, actions, arm, rng)
    chosen, highest = 1, -np.inf
    for t in range(1, len(poses)-4):
        size = np.linalg.norm(poses[t+1, :2] - poses[t, :2])
        turn = abs(q.sim.wrap(poses[t+1, 2]-poses[t, 2]))
        offset = q.basis(poses[t, 2]) @ (actions[t-1] - poses[t, :2])
        score = {"turn": turn, "move": size, "joint": turn*size,
                 "moment": turn * size / (5 + abs(offset[0]))}[arm]
        if score > highest:
            highest, chosen = score, t
    return np.array([[*poses[0], 256, 256, 0], [*poses[chosen], *actions[chosen-1], chosen]], np.float32)


def pair_features(d, arm, rng):
    p, a = d["observed"], d["commands"]
    v = fit.temporal_features(p, a)[0]
    pair = retained(p, a, arm, rng)
    for x in pair:
        rot = q.basis(x[2])
        v = np.r_[v, rot @ (p[-1, :2]-x[:2]), q.sim.wrap(p[-1, 2]-x[2]), rot @ (x[3:5]-x[:2]), x[-1]]
    return v


def action_scores(outcome, ids):
    return np.take_along_axis(outcome, ids[:, None, :], axis=1).squeeze(1)


def fit_pooled(features, labels, split, end, seed, workers):
    m = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1., n_jobs=workers, random_state=seed)
    m.fit(features[:, :split].reshape(-1, features.shape[-1]),
          np.broadcast_to(labels[None, :split], (len(features), *labels[:split].shape)).reshape(-1, 80))
    return np.stack([m.predict(part[split:end]).reshape(-1, 16, 5).argmax(1) for part in features])


def pooled_controls(data, outcomes, seed, workers, siblings=3):
    pre, cut = 96*siblings, 128*siblings
    rng = np.random.default_rng(seed)
    xs = np.array([[pair_features(d, arm, rng) for d in data] for arm in PAIR_RULES])
    candidates = fit_pooled(xs, outcomes, pre, cut, seed, workers)
    fit_scores = np.stack([action_scores(outcomes[pre:cut], a) for a in candidates])
    causal = fit_scores.mean((1, 2)).argmax()
    hind = fit_scores.mean(1).argmax(0)
    v = fit_pooled(xs, outcomes, cut, len(data), seed, workers)
    return {**dict(zip(PAIR_RULES, v)), "causal": v[causal], "hindsight": np.stack([v[x, :, i] for i, x in enumerate(hind)], 1)}, {
        "causal": PAIR_RULES[causal], "hindsight": [PAIR_RULES[x] for x in hind]}


def recurrent(data, success, seed, work, split=384, width=16, exclude_recent=0):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    seqs, context = [], []
    for d in data:
        p, a = d["observed"], d["commands"]
        inputs = []
        for i in range(1, len(p)-exclude_recent):
            mat = q.basis(p[i-1, 2])
            inputs.append([*(mat @ (p[i, :2]-p[i-1, :2])/5), q.sim.wrap(p[i, 2]-p[i-1, 2])*10,
                           *(mat @ (a[i-1]-p[i-1, :2])/100)])
        seqs.append(torch.tensor(inputs, dtype=torch.float32))
        context.append(fit.temporal_features(p, a)[0])
    lengths = torch.tensor([len(x) for x in seqs])
    xx = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    yy = torch.tensor(success[:split].reshape(split, -1), dtype=torch.float32)
    cc = torch.tensor(np.stack(context), dtype=torch.float32)
    cc = (cc-cc[:split].mean(0)) / cc[:split].std(0).clamp_min(1)
    actor = nn.GRU(xx.shape[-1], width, batch_first=True)
    head = nn.Sequential(nn.Linear(width+cc.shape[-1], 64), nn.Tanh(), nn.Linear(64, 80))
    optim = torch.optim.AdamW(list(actor.parameters())+list(head.parameters()), lr=.003)
    def forward(ids):
        hidden = actor(xx[ids])[0][torch.arange(len(ids)), lengths[ids]-1]
        return head(torch.cat([hidden, cc[ids]], dim=1))
    for _ in range(80):
        for ids in torch.randperm(split).split(64):
            optim.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(forward(ids), yy[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(actor.parameters())+list(head.parameters()), 1.)
            optim.step()
    torch.save({"encoder": actor.state_dict(), "head": head.state_dict()}, work/f"gru_{seed}.pt")
    with torch.no_grad():
        return forward(torch.arange(split, len(data))).view(-1, 16, 5).argmax(1).numpy()


def reactive(job):
    data, plan, choices = job
    d = data
    if d.get("multi", False):
        from physical_qualification_multi import make_env
        env = make_env(int(d["factual"]), 0)
    else:
        env = q.sim.make_env(q.sim.COG_CLASSES[q.CLASSES[int(d["factual"])]])
        env.reset(seed=0)
    x, y, angle, ax, ay, vx, vy = d["snapshot"]
    center = np.array([x, y])+q.sim.rotate(q.sim.BLOCK_CENTER, angle)
    query_angle = d["observed"][-1, 2]
    result = np.full((16, 5), np.nan)
    stops = 0
    for a, g in choices:
        goal = plan["goals_degrees"][g]
        seq = d["paths"][a]
        direction = (seq[-1] - seq[-2]) / 6.
        q.sim.place(env, (ax, ay), center, angle)
        env.agent.velocity = (vx, vy)
        prior = d["commands"][-1]
        measured = 0.
        withdrawal = None
        violation = False
        for t, cmd in enumerate(seq):
            if withdrawal is None:
                over = np.sign(goal) * (measured - goal)
                if abs(measured-goal) <= plan.get("feedback_tolerance", 5) or 0 < over < 60:
                    stops += 1
                    withdrawal = np.clip(prior-50*direction, 0., 512.)
            prior = cmd if withdrawal is None else withdrawal
            frame = env.step(prior)[0]
            if withdrawal is None:
                measured = np.degrees(q.sim.wrap(q.pixel_pose(frame)[2]-query_angle))
            points = q.sim.keypoints(env)
            pos = np.asarray(env.agent.position)
            violation |= bool(((pos < 0) | (pos > 512)).any() or ((points < 0) | (points > 512)).any())
        turn = np.degrees(q.sim.wrap(env.block.angle-angle))
        result[a, g] = q.score_turn(turn, violation, plan)[1][g]
    env.close()
    return result, len(choices), stops


def stats(table, selections, siblings=3):
    values = {}
    for arm, seeds in selections.items():
        matrix = np.stack([action_scores(table, v) for v in seeds], axis=-1)
        assert np.isfinite(matrix).all()
        values[arm] = matrix.reshape(-1, siblings, 5, len(seeds))
    metrics = {k: {"success": q.bootstrap(v), "by_seed": v.mean((0, 1, 2)).tolist()} for k, v in values.items()}
    simple = ("recent", "zero", "fixed", "random", "coverage", "visual_contact", "fifo", "streaming", "gru")
    best = max(simple, key=lambda k: values[k].mean())
    denom = values["full"].mean()-values["recent"].mean()
    differences = {k+"-"+j: q.bootstrap(values[k]-values[j]) for k, j in (
        ("full", "recent"), ("causal", "recent"), ("causal", best), ("hindsight", "causal"))}
    return dict(metrics=metrics, strongest_simple=best, differences=differences,
                recovery=float((values["causal"]-values["recent"]).mean()/denom) if denom > 0 else None)


def main():
    args = q.arguments()
    dev = json.loads((args.out/"decisions.json").read_text())
    state = json.loads((args.out/"state.json").read_text())
    assert dev["paired"]["full-recent"][0] >= .15 and state["information_gain"][0] >= .15
    plan = json.loads((args.out/"plan.json").read_text())
    rows = q.record_data(args.base)
    data = [dict(np.load(args.work/"branches"/(r["id"]+".npz"))) for r in rows]
    labels = np.array([d["success"][int(d["factual"])] for d in data], dtype=float)
    t = time.perf_counter()
    selected, rules, timings = {}, {}, {}
    resume = (args.out/"controls_open.json").exists()
    for seed in dev["seeds"]:
        if resume:
            with np.load(args.work/f"choices_{seed}.npz") as frozen:
                for arm in frozen.files:
                    selected.setdefault(arm, []).append(frozen[arm])
            continue
        start = time.perf_counter()
        choices, rules[seed] = pooled_controls(data, labels, seed, args.workers)
        mid = time.perf_counter()
        choices["gru"] = recurrent(data, labels, seed, args.work)
        timings[seed] = [mid-start, time.perf_counter()-mid]
        for arm in ("recent", "zero", "full", "streaming"):
            choices[arm] = np.load(args.work/f"decisions_{arm}_{seed}.npz")["decisions"]
        for arm, decisions in choices.items():
            selected.setdefault(arm, []).append(decisions)
        np.savez_compressed(args.work/f"choices_{seed}.npz", **choices)
        print("Scored", seed, rules[seed], timings[seed])
    record = dict(open_loop=stats(labels[384:], selected), rules=rules, seeds=dev["seeds"], seconds_pooled_gru=timings,
                  plan_sha256=q.sha(args.out/"controls_plan.json"), code_sha256=q.sha(Path(__file__)),
                  job_id=os.environ["SLURM_JOB_ID"], candidate_predictions_per_method=96*16*5*3)
    if resume:
        frozen = json.loads((args.out/"controls_open.json").read_text())
        assert record["open_loop"] == frozen["open_loop"]
        record = frozen
        record["feedback_job_id"] = os.environ["SLURM_JOB_ID"]
        record["feedback_code_sha256"] = q.sha(Path(__file__))
    else:
        q.dump(args.out/"controls_open.json", record)
    jobs = []
    for i, d in enumerate(data[384:]):
        combos = sorted({(int(a), int(g)) for arr in selected.values() for seed in arr for g, a in enumerate(seed[i])})
        jobs.append((d, plan, combos))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        feedback = pool.map(reactive, jobs)
    table = np.array([x[0] for x in feedback])
    np.save(args.work/"reactive.npy", table)
    record.update(feedback=stats(table, selected), unique_action_goals=sum(x[1] for x in feedback),
                  early_stop_count=sum(x[2] for x in feedback), feedback_steps=32*sum(x[1] for x in feedback),
                  runtime_seconds=time.perf_counter()-t)
    q.dump(args.out/"controls.json", record)


if __name__ == "__main__":
    main()
