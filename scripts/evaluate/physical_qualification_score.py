from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q

ARMS = ("recent", "full", "zero", "fifo", "fixed", "random", "visual_contact", "coverage", "streaming")
BYTES = {"recent": 0, "zero": 0, "fifo": 48, "fixed": 48, "random": 64, "visual_contact": 56, "coverage": 48, "streaming": 64}


def temporal_features(poses, commands):
    now = poses[-1]
    b = q.basis(now[2])
    angles = q.sim.wrap(poses[:, 2] - now[2])
    cent = (poses[:, :2] - now[:2]) @ b.T
    ctrl = (commands - now[:2]) @ b.T
    recent = np.r_[now[:2], np.cos(now[2]), np.sin(now[2]), cent[-4:].ravel(), angles[-4:], ctrl[-4:].ravel()]
    return recent, cent, angles, ctrl


def frame_pair(poses, commands, arm, rng):
    n = len(poses)-4
    if arm == "fixed":
        index = [0, 19]
    elif arm == "fifo":
        index = [n-2, n-1]
    elif arm == "random":
        index = [0, 1]
        state = int(rng.integers(1, 2**63))
        for k in range(2, n):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            j = (state * (k+1)) >> 64
            if j < 2:
                index[j] = k
    elif arm == "visual_contact":
        best = (-1., 0, 1)
        for k in range(n-1):
            turn = abs(q.sim.wrap(poses[k+1, 2]-poses[k, 2]))
            distance = np.linalg.norm(poses[k+1, :2]-poses[k, :2])
            best = max(best, (turn * 50+distance, k, k+1))
        index = best[1:]
    elif arm == "coverage":
        left, right = 0, 1
        for k in range(2, n):
            if k >= 2 * right:
                right = k
        index = [left, right]
    else:
        raise KeyError(arm)
    data = []
    for t in sorted(index):
        cmd = commands[t-1] if t else np.array([256., 256.])
        data.append(np.r_[poses[t], cmd, t].astype(np.float32))
    return np.stack(data)


def summary(poses, commands):
    state = np.zeros(16, np.float32)
    state[:3] = poses[0]
    for t in range(1, len(poses)):
        last = poses[t-1]
        mat = q.basis(last[2])
        trans = mat @ (poses[t, :2] - last[:2])
        turn = q.sim.wrap(poses[t, 2]-last[2])
        approach = mat @ (commands[t-1] - last[:2])
        size = np.linalg.norm(trans) + 40*abs(turn)
        state[3:6] += [*trans, turn]
        state[6:9] += [*np.abs(trans), abs(turn)]
        state[9:11] += approach * size
        state[11:13] += approach * turn
        state[13] += size
        state[14:16] += turn*trans
    return state


def features(poses, commands, arm, rng):
    recent, cent, angles, ctrl = temporal_features(poses, commands)
    if arm == "recent":
        return recent
    if arm == "zero":
        return np.r_[recent, np.zeros(21)]
    if arm in {"full", "streaming"}:
        acc = summary(poses, commands)
        first_offset = q.basis(acc[2]) @ (poses[-1, :2] - acc[:2])
        first = np.r_[first_offset, q.sim.wrap(poses[-1, 2] - acc[2])]
        stats = np.r_[first, acc[3:9], acc[9:13] / (1e-6 + acc[13]), acc[14:16]]
        if arm == "streaming":
            return np.r_[recent, stats]
        sequence = np.column_stack([cent[1:], angles[1:], ctrl])
        return np.r_[recent, stats, sequence.mean(0), sequence.std(0), sequence.min(0), sequence.max(0)]
    pair = frame_pair(poses, commands, arm, rng)
    out = []
    for p in pair:
        mat = q.basis(p[2])
        rel = mat @ (poses[-1, :2] - p[:2])
        out.extend([*rel, q.sim.wrap(poses[-1, 2] - p[2]), *(mat @ (p[3:5]-p[:2])), p[-1]])
    return np.r_[recent, out]


def ijepa_series(args, rows, split):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    feat = args.base / (q.PROTOCOL + "-ijepa") / "features"
    z = [np.load(feat / (r["id"]+".npy"), mmap_mode="r")[:r["query_frame"]+1] for r in rows]
    train = np.concatenate([v[::4] for v in z[:split]])
    norm = StandardScaler().fit(train)
    pca = PCA(16, svd_solver="randomized", random_state=17).fit(norm.transform(train))
    return [pca.transform(norm.transform(x)) for x in z]


def class_probes(args, rows, datas, split, seeds):
    z = ijepa_series(args, rows, split)
    labs = np.array([int(d["factual"]) for d in datas])
    probes = {}
    for name in ("observed", "poses", "ijepa"):
        for subset in ("recent", "reset_recent", "full"):
            y = []
            for i, d in enumerate(datas):
                a = d["commands"]
                if name == "ijepa":
                    v = z[i]
                    recent = np.r_[v[-4:].ravel(), a[-4:].ravel()]
                    first = np.r_[v[0], v[-1]-v[0]]
                    full = np.r_[v.mean(0), v.std(0), v.min(0), v.max(0), a.mean(0), a.std(0)]
                else:
                    v = d[name]
                    recent = temporal_features(v, a)[0]
                    first = np.r_[q.basis(v[0, 2]) @ (v[-1, :2]-v[0, :2]), q.sim.wrap(v[-1, 2]-v[0, 2])]
                    full = features(v, a, "full", None)[len(recent):]
                if subset == "recent":
                    y.append(recent)
                elif subset == "reset_recent":
                    y.append(np.r_[recent, first])
                else:
                    y.append(np.r_[recent, first, full])
            x = np.asarray(y)
            rates = []
            for seed in seeds:
                model = ExtraTreesClassifier(n_estimators=192, min_samples_leaf=2, max_features=1., n_jobs=args.workers, random_state=seed)
                model.fit(x[:split], labs[:split])
                rates.append(model.predict(x[split:]) == labs[split:])
            rates = np.stack(rates, axis=-1)
            probes[name+"_"+subset] = dict(accuracy=q.bootstrap(rates.reshape(-1, 3, len(seeds))),
                                           seeds=rates.mean(0).tolist(), dim=x.shape[-1])
    q.dump(args.out/"diagnostic_class_probes.json", dict(arms=probes, seeds=seeds, job_id=os.environ["SLURM_JOB_ID"]))


def train_and_score(args, datas, split, seeds):
    ok = np.array([d["success"][int(d["factual"])] for d in datas], dtype=float)
    cost = np.array([d["errors"][int(d["factual"])] for d in datas], dtype=float)
    choices, metrics = {}, {}
    held = ok[split:]
    for arm in ARMS:
        print("Fitting", arm)
        per_seed = []
        took = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            t = time.perf_counter()
            x = np.array([features(d["observed"], d["commands"], arm, rng) for d in datas])
            inputs_elapsed = time.perf_counter()-t
            assert np.isfinite(x).all()
            model = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=2, max_features=1., n_jobs=args.workers, random_state=seed)
            t = time.perf_counter()
            model.fit(x[:split], ok[:split].reshape(split, -1))
            fit = time.perf_counter()-t
            t = time.perf_counter()
            pred = model.predict(x[split:]).reshape(held.shape)
            pred_time = time.perf_counter()-t
            a = pred.argmax(1)
            per_seed.append(a)
            took.append([inputs_elapsed, fit, pred_time])
            np.savez_compressed(args.work/f"decisions_{arm}_{seed}.npz", decisions=a, pred=pred)
        best = np.arange(held.shape[0])[:, None]
        goals = np.arange(held.shape[2])[None, :]
        rates = np.stack([held[best, a, goals] for a in per_seed], axis=-1)
        error = np.stack([cost[split:][best, a, goals] for a in per_seed], axis=-1)
        choices[arm] = rates.reshape(-1, 3, 5, len(seeds))
        metrics[arm] = dict(success=q.bootstrap(choices[arm]), seeds=rates.mean((0, 1)).tolist(),
                            turn_error_deg=q.bootstrap(error.reshape(-1, 3, 5, len(seeds))), feature_dim=x.shape[1],
                            persistent_bytes=BYTES.get(arm), seconds_input_fit_predict=took)
    diffs = {k+"-recent": q.bootstrap(v-choices["recent"]) for k, v in choices.items() if k != "recent"}
    diffs.update({"full-"+k: q.bootstrap(choices["full"]-v) for k, v in choices.items() if k not in {"full", "recent"}})
    result = dict(arms=metrics, paired=diffs, factual_state_success=q.bootstrap(held.max(1).reshape(-1, 3, 5)), seeds=seeds)
    return result


def main():
    start = time.perf_counter()
    args = q.arguments()
    rows = q.record_data(args.base)
    datas = [dict(np.load(args.work / "branches" / (r["id"] + ".npz"))) for r in rows]
    assert len(datas) == 480
    split = sum(r["split"] == "train" for r in rows)
    assert split == 384
    assert all(r["split"] == "validation" for r in rows[split:])
    reader = json.loads((args.out / "reader_plan.json").read_text())
    seeds = reader["reader"]["seeds"]
    result = train_and_score(args, datas, split, seeds)
    result.update(reader_sha256=q.sha(args.out / "reader_plan.json"), code_sha256=q.sha(Path(__file__)),
                  job_id=os.getenv("SLURM_JOB_ID"), runtime_seconds=time.perf_counter()-start)
    q.dump(args.out/"decisions.json", result)
    print(result["paired"])
    class_probes(args, rows, datas, split, seeds)


if __name__ == "__main__":
    main()
