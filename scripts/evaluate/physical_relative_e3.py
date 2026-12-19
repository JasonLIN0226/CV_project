"""Finite causal reference and recurrent control for the relative-rotation screen."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import physical_relative as rel
from physical_relative import ROOT, GOALS, SEEDS, IDS, N, TOL, st, q


MASK = np.arange(256, dtype=np.uint16)
FIXED = dict(first_pair=0, last_pair=255, max_response=240)


def candidates(row):
    p, a = row["observed"][:-4], row["commands"][:-4]
    c = np.column_stack([p[:-1], p[1:], a]).astype(np.float32)
    assert c.shape[1] == 8 and c[0].nbytes == 32
    return c


def changes(c):
    x = c.astype(float)
    theta = x[:, 2]
    b = np.stack([np.cos(theta), np.sin(theta), -np.sin(theta), np.cos(theta)], 1).reshape(-1, 2, 2)
    move = np.einsum("bij,bj->bi", b, x[:, 3:5]-x[:, :2])
    waypoint = np.einsum("bij,bj->bi", b, x[:, 6:8]-x[:, :2])
    return move, q.sim.wrap(x[:, 5]-theta), waypoint, b


def retained(c, masks=MASK):
    move, turn, waypoint, _ = changes(c)
    mag = np.linalg.norm(move, axis=1) + 50*np.abs(turn)
    index = np.zeros(len(masks), int)
    for step in range(1, len(c)):
        delta = waypoint[step]-waypoint[index]
        code = (4*(mag[step] > mag[index]) + 2*(turn[step]*turn[index] < 0.)
                + (np.sum(delta*delta, axis=1) < 32.**2))
        index[((masks >> code) & 1) > 0] = step
    if len(masks) == 256:
        assert index[0] == 0 and index[255] == len(c)-1 and index[240] == mag.argmax()
    return c[index]


def record_features(rec, row):
    p, a = row["observed"], row["commands"]
    move, turn, waypoint, rot = changes(rec)
    now = np.einsum("bij,bj->bi", rot, p[-1, :2]-rec[:, :2])
    angle = q.sim.wrap(p[-1, 2]-rec[:, 2].astype(float))
    recent = st.fit.temporal_features(p[-4:], a[-4:])[0]
    return np.column_stack([np.tile(recent, (len(rec), 1)), move, turn, waypoint, now, angle])


def cache(rows):
    examples, obs_id, counts, idx = [], [], [], []
    offset = 0
    for i, row in enumerate(rows):
        output = retained(candidates(row))
        rec, inverse, count = np.unique(output, axis=0, return_inverse=True, return_counts=True)
        examples.append(record_features(rec, row))
        obs_id.extend([i]*len(rec))
        counts.extend(count/len(MASK))
        idx.append(inverse.reshape(-1)+offset)
        offset += len(rec)
    return np.vstack(examples), np.array(obs_id), np.array(counts), np.stack(idx)


def pooled_weights(train, sample_weights, owner, labels, query, seed, workers):
    phi = np.deg2rad(labels[..., 3])
    y = np.stack([np.sin(phi), np.cos(phi), labels[..., 6]], axis=-1).reshape(len(labels), -1)
    model = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1.,
                                n_jobs=workers, random_state=seed)
    model.fit(train, y[owner], sample_weight=sample_weights)
    weight = np.zeros((len(query), len(labels)))
    for tree, src, dest in zip(model.estimators_, model.apply(train).T, model.apply(query).T):
        count = tree.tree_.n_node_samples[dest]
        start = np.bincount(src, minlength=tree.tree_.node_count).cumsum()[dest]-count
        offset = np.arange(count.sum()) - np.repeat(count.cumsum()-count, count)
        member = np.argsort(src)[np.repeat(start, count)+offset]
        scale = np.repeat(tree.tree_.weighted_n_node_samples[dest], count)
        pair = np.repeat(np.arange(len(dest)), count), owner[member]
        np.add.at(weight, pair, sample_weights[member]/scale)
    weight /= len(model.estimators_)
    np.testing.assert_allclose(weight.sum(1), 1., atol=1.e-10)
    np.testing.assert_allclose(weight @ y, model.predict(query), atol=1.e-10)
    return weight


def all_plans(w, idx, labels):
    pairs = st.paired(idx)
    p = np.zeros((len(MASK), len(pairs), 6, 6, IDS, len(GOALS)))
    def unpack(ids):
        key, inverse = np.unique(ids, return_inverse=True)
        return key, inverse.reshape(ids.shape).T
    indices = [(unpack(a), unpack(b)) for a, b in pairs]
    for action in range(IDS):
        a, b = labels[:, action], labels[:, IDS-1-action]
        ia, ib = np.flatnonzero(a[:, 6] == 0), np.flatnonzero(b[:, 6] == 0)
        if not len(ia) or not len(ib):
            continue
        ib = ib[b[ib, 3].argsort()]
        turns = (b[ib, 3][None, :] + np.array([-360., 0., 360.])[:, None]).ravel()
        starts = a[ia, 3, None] - GOALS
        lo = np.searchsorted(turns, starts-TOL, side="left")
        hi = np.searchsorted(turns, starts+TOL, side="right")
        for f, ((ka, xa), (kb, xb)) in enumerate(indices):
            cumul = np.pad(w[kb][:, np.tile(ib, 3)].cumsum(1), ((0, 0), (1, 0)))
            mass = (cumul[:, hi]-cumul[:, lo]).transpose(1, 0, 2).reshape(len(ia), -1)
            joint = (w[ka][:, ia] @ mass).reshape(len(ka), len(kb), len(GOALS))
            p[:, f, :, :, action, :] = joint[xa[:, :, None], xb[:, None, :]]
    direct = rel.weighted_planner(w[idx[:, 240]], labels)[1]
    np.testing.assert_allclose(p[240], direct, atol=1.e-10)
    return (p >= p.max(-2, keepdims=True)-1.e-12).argmax(-2)


def reference(data, train_only, seed, workers):
    x, owner, counts, mapping = data
    def predict(split, end):
        n, m = np.searchsorted(owner, [split, end])
        w = pooled_weights(x[:n], counts[:n], owner[:n], train_only[:split], x[n:m], seed, workers)
        return all_plans(w, mapping[split:end]-n, train_only[:split])
    train_ids = predict(st.INNER, N)
    inner = st.paired(train_only[st.INNER:N])
    ok = rel.score(inner[:, 0, :, None], inner[:, 1, None, :, ::-1])[1]
    score = np.take_along_axis(ok[None], train_ids[..., None, :], axis=-2).squeeze(-2)
    best = int(score.sum((1, 2, 3, 4)).argmax())
    informed = score.sum((1, 2, 3)).argmax(0)
    dev = predict(N, len(mapping))
    ids = {name: dev[mask] for name, mask in FIXED.items()}
    ids.update(causal=dev[best], hindsight=np.stack([dev[m, ..., g] for g, m in enumerate(informed)], -1))
    return ids, dict(causal=best, hindsight=informed.tolist(), inner_success=float(score[best].mean()))


def recurrent(rows, labels, seed, workers, dest):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    seqs, context = [], []
    for d in rows:
        p, a = d["observed"], d["commands"]
        x = []
        for i in range(1, len(p)-4):
            R = q.basis(p[i-1, 2])
            x.append([*(R @ (p[i, :2]-p[i-1, :2])/5), q.sim.wrap(p[i, 2]-p[i-1, 2])*10,
                      *(R @ (a[i-1]-p[i-1, :2])/100)])
        seqs.append(torch.tensor(x, dtype=torch.float32))
        context.append(st.fit.temporal_features(p[-4:], a[-4:])[0])
    sizes = torch.tensor([len(x) for x in seqs])
    padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    cc = torch.tensor(np.stack(context), dtype=torch.float32)
    cc = (cc-cc[:N].mean(0)) / cc[:N].std(0).clamp_min(1.)
    angle = np.deg2rad(labels[..., 3])
    target = np.stack([np.sin(angle), np.cos(angle), labels[..., 6]], axis=-1).reshape(N, -1)
    target = torch.tensor(target, dtype=torch.float32)
    gru = nn.GRU(padded.shape[-1], 8, batch_first=True)
    head = nn.Sequential(nn.Linear(cc.shape[1]+8, 64), nn.Tanh(), nn.Linear(64, target.shape[1]))
    params = list(gru.parameters())+list(head.parameters())
    opt = torch.optim.AdamW(params, lr=.003)
    def encode(ix):
        return gru(padded[ix])[0][torch.arange(len(ix)), sizes[ix]-1]
    for _ in range(80):
        for ix in torch.randperm(N).split(64):
            opt.zero_grad()
            output = head(torch.cat([encode(ix), cc[ix]], dim=1))
            nn.functional.mse_loss(output, target[ix]).backward()
            nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
    torch.save(gru.state_dict(), dest/f"gru_{seed}.pt")
    with torch.no_grad():
        code = encode(torch.arange(len(rows))).numpy()
    assert code[0].nbytes == 32
    features = np.column_stack([code, np.stack(context)])
    forest, y = rel.fit(features, labels, seed, workers)
    w = rel.weights(forest, features[:N], features[N:])
    return rel.weighted_planner(w, labels)[0]


def summarize(choices, metrics):
    scores, info = {}, {}
    for arm, actions in choices.items():
        scores[arm], info[arm] = rel.measure(actions, metrics)
        info[arm]["historical_bytes"] = rel.SIZE.get(arm, 64)
    ordinary = [arm for arm in scores if arm not in ("full", "causal", "hindsight")]
    best = max(ordinary, key=lambda arm: scores[arm].mean())
    gain = scores["full"] - scores["recent"]
    diff = scores["causal"] - scores["recent"]
    lift = scores["causal"] - scores[best]
    ceiling = metrics["success"].max(-2)[..., None].astype(float)
    paired = dict(full_minus_recent=gain, causal_minus_recent=diff, causal_minus_best=lift,
                  hindsight_minus_causal=scores["hindsight"]-scores["causal"],
                  recovery_margin=diff-.7*gain, full_minus_best=scores["full"]-scores[best],
                  ceiling_minus_best=ceiling-scores[best])
    return dict(by_arm=info, strongest_simple=best, ceiling=q.bootstrap(ceiling),
                paired={k:q.bootstrap(v) for k, v in paired.items()},
                recovery=float(diff.mean()/gain.mean()) if gain.mean() > 0 else None,
                pass_thresholds=bool(gain.mean() >= .15 and diff.mean() >= .7*gain.mean() and lift.mean() >= .10))


def main():
    args = q.arguments()
    dest = args.base / "runs" / ROOT
    raw = args.work.parent / ROOT
    screen = json.loads((dest/"screen.json").read_text())
    assert screen["status"] == "E3_continue"
    assert screen["hashes"]["physical_relative.py"] == q.sha(Path(rel.__file__))
    assert screen["measure_sha256"] == q.sha(raw/"measures.npz")
    assert screen["action_sha256"] == q.sha(raw/"actions.npz")
    with np.load(raw/"actions.npz") as f:
        choices = dict(f)
    with np.load(raw/"measures.npz") as f:
        metrics = dict(f)
    summary = raw/"e3_choices.npz"
    if args.smoke:
        result = json.loads((dest/"open.json").read_text())
        assert result["choices_sha256"] == q.sha(summary)
        with np.load(summary) as f:
            choices = dict(f)
        assert result["open"] == summarize(choices, metrics)
    else:
        rows = st.data_and_tables(args)[0]
        train = np.stack([d["branches"][int(d["factual"])] for d in rows[:N]])
        visible = [{k:d[k] for k in ("observed", "commands")} for d in rows]
        start = time.perf_counter()
        pooled = cache(visible)
        elapsed = time.perf_counter()-start
        print("Cached candidate records", len(pooled[0]), elapsed)
        extra, rules, timing = {}, {}, {}
        for seed in SEEDS:
            start = time.perf_counter()
            selected, rules[seed] = reference(pooled, train, seed, args.workers)
            half = time.perf_counter()
            print("Causal", seed, rules[seed], "seconds", half-start)
            selected["gru"] = recurrent(visible, train, seed, args.workers, raw)
            timing[seed] = dict(reference_s=half-start, recurrent_s=time.perf_counter()-half)
            for k, ids in selected.items():
                extra.setdefault(k, []).append(ids)
        choices.update({k:np.stack(v) for k, v in extra.items()})
        np.savez_compressed(summary, **choices)
        result = dict(open=summarize(choices, metrics), seeds=SEEDS, selected_masks=rules,
                      e3_job=os.environ["SLURM_JOB_ID"], choices_sha256=q.sha(summary),
                      e3_plan_sha256=q.sha(dest/"e3_plan.md"), code_sha256=q.sha(Path(__file__)),
                      initial_screen_sha256=q.sha(dest/"screen.json"), cache_s=elapsed, elapsed=timing)
        assert result["open"]["paired"]["full_minus_recent"] == screen["full_minus_recent"]
        q.dump(dest/"open.json", result)
        print("Open", result["open"]["strongest_simple"], result["open"]["paired"])
    if not (dest/"feedback.json").exists():
        print("Visual correction table still pending. Use --smoke to verify and join it once available.")
        return
    fb = json.loads((dest/"feedback.json").read_text())
    assert fb["table_sha256"] == q.sha(raw/"feedback.npz")
    assert fb["e3_plan_sha256"] == result["e3_plan_sha256"]
    with np.load(raw/"feedback.npz") as f:
        feedback = dict(f)
    result.update(corrected=summarize(choices, feedback), feedback_job=fb["job_id"],
                  join_job=os.environ["SLURM_JOB_ID"], feedback_sha256=q.sha(dest/"feedback.json"))
    q.dump(dest/"e3.json", result)
    print("Corrected", result["corrected"]["strongest_simple"], result["corrected"]["paired"])


if __name__ == "__main__":
    main()
