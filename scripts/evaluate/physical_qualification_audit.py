"""Post-run paired uncertainty and independent reader reproduction on existing development data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_qualification as q
import physical_qualification_controls as ctl
import physical_qualification_score as fit


SEEDS = (17, 29, 43)


def paired_metrics(scores, strongest, ceiling=None):
    gain = scores["full"] - scores["recent"]
    captured = scores["causal"] - scores["recent"]
    x = {"full-recent": gain, "causal-recent": captured, "causal-minus-70pct-threshold": captured-.7*gain,
         "causal-minus-strongest": scores["causal"] - scores[strongest],
         "full-minus-strongest": scores["full"] - scores[strongest],
         "hindsight-minus-causal": scores["hindsight"]-scores["causal"]}
    if ceiling is not None:
        x["ceiling-minus-strongest"] = ceiling[..., None]-scores[strongest]
    n = len(gain)
    idx = np.random.default_rng(12012).integers(0, n, (20000, n))
    denom = gain.reshape(n, -1).mean(axis=1)[idx].mean(axis=1)
    num = captured.reshape(n, -1).mean(axis=1)[idx].mean(axis=1)
    ratio = [float(captured.mean()/gain.mean()), *np.quantile(num/denom, [.025, .975]).tolist()] if (denom > 0).all() else None
    return dict(strongest=strongest, paired={k: q.bootstrap(v) for k, v in x.items()}, recovery=ratio,
                nonzero={k: q.bootstrap(v[..., [0, 1, 3, 4], :]) for k, v in x.items()},
                nonpositive_bootstrap_denominators=int((denom <= 0).sum()))


def reproduce(args, name, data, arm, labels, split, seed, saved_ids):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    x = np.stack([fit.features(d["observed"], d["commands"], arm, rng) for d in data])
    now = time.perf_counter()
    model = ExtraTreesRegressor(n_estimators=192, max_features=1., min_samples_leaf=2, n_jobs=1, random_state=seed)
    model.fit(x[:split], labels[:split].reshape(split, -1))
    end = time.perf_counter()
    times = []
    for _ in range(5):
        t = time.perf_counter()
        ids = model.predict(x[split:]).reshape(-1, 16, 5).argmax(axis=1)
        times.append(time.perf_counter()-t)
    n = len(ids)
    changed = int(np.sum(ids != saved_ids))
    old = ctl.action_scores(labels[split:], saved_ids)
    new = ctl.action_scores(labels[split:], ids)
    file = args.work / "checkpoints" / f"{name}_{arm}_{seed}.joblib"
    joblib.dump(model, file, compress=2)
    return dict(arm=arm, seed=seed, n_eval=n, modified_argmax=changed, changed_success=int(np.sum(old != new)),
                feature_sec=now-start, fit_sec=end-now, median_batch_sec=float(np.median(times)),
                checkpoint=file.name, bytes=file.stat().st_size, sha256=q.sha(file))


def evaluate(args, data, siblings, name):
    multi = siblings == 6
    prefix = "multi_" if multi else ""
    dest = args.work / "multi" if multi else args.work
    split = 128*siblings
    labels = np.stack([d["success"][int(d["factual"])] for d in data]).astype(float)
    assert labels.shape == (160*siblings, 16, 5)
    control = json.loads((args.out / (prefix+"controls.json")).read_text())
    raw = json.loads((args.out / (prefix+"decisions.json")).read_text())
    scores = {}
    costs = []
    for seed in SEEDS:
        decisions = dict(np.load(dest / (f"selection_{seed}.npz" if multi else f"choices_{seed}.npz")))
        for arm in fit.ARMS:
            panel = np.load(dest / (f"pred_{arm}_{seed}.npz" if multi else f"decisions_{arm}_{seed}.npz"))
            key = "ids" if multi else "decisions"
            ids = panel[key]
            if arm in ("full", "recent", "streaming", "fixed"):
                costs.append(reproduce(args, name, data, arm, labels, split, seed, ids))
            if arm in ("full", "recent", "streaming", "zero"):
                decisions[arm] = ids
            else:
                decisions["standalone_"+arm] = ids
        for arm, pick in decisions.items():
            scores.setdefault(arm, []).append(pick)
    report = {"runtime_replay": costs}
    for stage, y in (("open_loop", labels[split:]), ("feedback", np.load(dest / "reactive.npy"))):
        by_arm = {}
        for arm, picks in scores.items():
            if stage == "feedback" and arm.startswith("standalone_"):
                continue
            matrix = np.stack([ctl.action_scores(y, ids) for ids in picks], axis=-1)
            assert np.isfinite(matrix).all()
            by_arm[arm] = matrix.reshape(32, siblings, 5, 3)
            if arm.startswith("standalone_"):
                expected = raw["metrics" if multi else "arms"][arm[len("standalone_"):]]["success"]
            else:
                expected = control[stage]["metrics"][arm]["success"]
            assert np.allclose(q.bootstrap(by_arm[arm]), expected), (name, stage, arm, expected)
        best = max((k for k in by_arm if k not in ("causal", "hindsight", "full")), key=lambda k: by_arm[k].mean())
        ceiling = y.max(1).reshape(32, siblings, 5) if stage == "open_loop" else None
        report[stage] = paired_metrics(by_arm, best, ceiling)
    return report


def main():
    args = q.arguments()
    (args.work/"checkpoints").mkdir(exist_ok=True)
    rows = q.record_data(args.base)
    one = [dict(np.load(args.work/"branches"/(d["id"]+".npz"))) for d in rows]
    families = json.loads((args.out/"multi_families.json").read_text())
    many = [dict(np.load(args.work/"multi"/str(s)/f"query-{i}.npz"))
            for split in ("train", "dev") for s in families[split]["seeds"] for i in range(6)]
    report = dict(job_id=os.environ["SLURM_JOB_ID"], code_sha256=q.sha(Path(__file__)),
                  v4=evaluate(args, one, 3, "v4"), multi=evaluate(args, many, 6, "multi"))
    q.dump(args.out/"audit.json", report)
    for tag in ("v4", "multi"):
        print(tag, report[tag]["open_loop"])


if __name__ == "__main__":
    main()
