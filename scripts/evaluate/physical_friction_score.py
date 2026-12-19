"""Evaluate factual choices only. Keep the interventional table outside model fitting."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physical_friction as friction
import physical_qualification_score as fit
from physical_friction import q

SEEDS = (17, 29, 43)


def gather(table, actions):
    return np.take_along_axis(table, actions[:, None, :], axis=1).squeeze(1)


def paired_stats(table, errors, ids, effort, violations):
    def pick(v):
        selected = np.stack([gather(v, a) for a in ids], -1)
        return selected.astype(float).reshape(-1, 6, 5, len(ids))
    success = pick(table)
    best = table.max(1).reshape(-1, 6, 5, 1).astype(float)
    return success, dict(success=q.bootstrap(success), regret=q.bootstrap(best - success),
                         error=q.bootstrap(pick(errors)), mean_effort_px=q.bootstrap(pick(effort)),
                         violation=q.bootstrap(pick(violations)), by_seed=success.mean((0, 1, 2)).tolist(),
                         by_goal=success.mean((0, 1, 3)).tolist(),
                         by_friction=[q.bootstrap(success[:, i::2]) for i in range(2)])


def factual(rows, key):
    return np.stack([d[key][:, int(d["factual"])] for d in rows])


def evaluate(args, rows, train, directory, info):
    labels = factual(rows, "success").astype(float)
    errors = factual(rows[train:], "errors")
    branches = factual(rows[train:], "branches")
    assert np.isfinite(branches).all() and np.isfinite(errors).all()
    targets = np.stack([divmod(int(d["factual"]), 2) for d in rows])
    metrics = {name: {} for name in friction.MENUS}
    successes = {name: {} for name in friction.MENUS}
    diagnostics, times = {}, {}
    for arm in fit.ARMS:
        begin = time.perf_counter()
        ids, classification = [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            if seed == SEEDS[0] or arm == "random":
                x = np.stack([fit.features(d["observed"], d["commands"], arm, rng) for d in rows])
            params = dict(n_estimators=192, min_samples_leaf=2, max_features=1., random_state=seed,
                          n_jobs=args.workers)
            if arm in {"recent", "full", "streaming"}:
                classifier = ExtraTreesClassifier(**params).fit(x[:train], targets[:train])
                classification.append(classifier.predict(x[train:]) == targets[train:])
            choices = []
            for i, menu in enumerate(friction.MENUS):
                model = ExtraTreesRegressor(**params).fit(x[:train], labels[:train, i].reshape(train, -1))
                pred = model.predict(x[train:]).reshape(-1, 16, 5)
                chosen = pred.argmax(1)
                choices.append(chosen)
                np.savez_compressed(directory / f"{arm}-{menu}-{seed}.npz", values=pred, actions=chosen)
            ids.append(choices)
        if classification:
            acc = np.stack(classification, -1).reshape(-1, 6, 2, 3)
            diagnostics[arm] = dict(cog=q.bootstrap(acc[:, :, 0]), friction=q.bootstrap(acc[:, :, 1]))
        for i, menu in enumerate(friction.MENUS):
            def broadcast(field):
                return np.broadcast_to(branches[:, i, :, field, None], errors[:, i].shape)
            s, metric = paired_stats(labels[train:, i], errors[:, i], [a[i] for a in ids],
                                     broadcast(4), broadcast(6))
            metric["persistent_bytes"] = fit.BYTES.get(arm)
            metrics[menu][arm], successes[menu][arm] = metric, s
            print(menu, arm, metric["success"], metric["regret"])
        times[arm] = time.perf_counter() - begin
    report = {}
    for i, menu in enumerate(friction.MENUS):
        observed = successes[menu]
        gain = observed["full"] - observed["recent"]
        paired = {k + "-recent": q.bootstrap(v - observed["recent"]) for k, v in observed.items()}
        paired["full-streaming"] = q.bootstrap(observed["full"] - observed["streaming"])
        ceiling = labels[train:, i].max(1).reshape(-1, 6, 5, 1)
        best = max((k for k in observed if k not in ("full", "recent", "zero")),
                   key=lambda k: observed[k].mean())
        state_gain = info["menus"][menu]["all_gain"][0]
        report[menu] = dict(metrics=metrics[menu], paired=paired, state_gain=state_gain,
                            strongest_screened=best, ceiling_minus_best=q.bootstrap(ceiling - observed[best]),
                            f1=bool(state_gain >= .15 and gain.mean() >= .15),
                            e3_impossible=bool((ceiling - observed[best]).mean() < .1))
    return dict(menus=report, diagnostics=diagnostics, seconds=times, seeds=SEEDS)


def main():
    args = q.arguments()
    directory, output = friction.config(args)
    info = json.loads(output.read_text())
    for p in (Path(friction.__file__), Path(q.__file__), args.out / "protocol.md"):
        assert q.sha(p) == info["files"][p.name]
    train = info["train"]["seeds"]
    dev = info["dev"]["seeds"]
    assert not set(train).intersection(dev)
    if not args.smoke:
        assert len(train) == 128 and len(dev) == 32
    data = list(friction.load_rows(directory, train + dev))
    report = evaluate(args, data, len(train)*6, directory, info)
    report.update(job=os.environ["SLURM_JOB_ID"], files={p.name: q.sha(p) for p in (
                  Path(__file__), Path(fit.__file__), output)})
    q.dump(output.with_suffix(".score.json"), report)


if __name__ == "__main__":
    main()
