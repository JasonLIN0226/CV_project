"""Audit disjoint-speed decisions and decompose the cost of two-slot retention."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results import physical_fetch_crosscal_search as X

C, P, OUT = X.C, X.P, X.OUT


def check_intervals(records):
    samples = np.random.default_rng(191223).integers(0, 6, (20_000, 6))
    for record in records.values():
        data = np.asarray(record["families"])
        assert data.shape == (6,)
        means = data[samples].sum(1)/6
        bounds = np.quantile(means, (.025, .975))
        np.testing.assert_allclose([data.mean(), *bounds], [record["mean"], *record["ci"]],
                                   rtol=0, atol=1e-12)


def totals(data):
    return np.asarray(data).reshape(6, 24, -1).mean((1, 2))


def values(y, choices):
    return np.take_along_axis(y, choices[:, None], axis=1)[:, 0]


def differences(y, policy, baseline):
    a = values(y, policy).astype(bool)
    b = values(y, baseline).astype(bool)
    changed = policy != baseline
    win, loss = a & ~b, ~a & b
    tie = changed & (a == b)
    np.testing.assert_array_equal(win.astype(int)+loss+tie, changed)
    return dict(changed=totals(changed), gained=totals(win), lost=totals(loss), tied=totals(tie))


def project(model, x, y, finite):
    n = len(x)
    full = model.predict(x)
    best = full.argmax(1)
    indices = np.asarray(list(combinations(range(x.shape[1]), 2)))
    choices = model.predict(x[:, indices].reshape(-1, 2)).argmax(1).reshape(n, len(indices), 5)
    estimated = np.take_along_axis(full, choices, axis=1).mean(2)
    observed = np.take_along_axis(y, choices, axis=1).mean(2)
    chosen = estimated.argmax(1)
    rows = np.arange(n)
    if not (choices == finite[:, None]).all(2).any(1).all():
        raise ValueError("Causal action not reachable from the reported pairs")
    estimates = dict(full=totals(values(full, best)), projected=totals(estimated[rows, chosen]),
                     finite=totals(values(full, finite)))
    factual = dict(full=totals(values(y, best)), projected=totals(observed[rows, chosen]),
                   finite=totals(values(y, finite)))
    raw = {}
    for tag, scores in (("estimated", estimates), ("factual", factual)):
        raw.update({tag+"_"+k:v for k,v in scores.items()})
        raw[tag+"_pair_limit"] = scores["full"]-scores["projected"]
        raw[tag+"_irreversibility"] = scores["projected"]-scores["finite"]
        np.testing.assert_allclose(scores["full"]-scores["finite"],
                                   raw[tag+"_pair_limit"]+raw[tag+"_irreversibility"], atol=1e-12)
    assert np.all(raw["estimated_pair_limit"] >= -1e-12)
    assert np.all(raw["estimated_irreversibility"] >= -1e-12)
    raw["privileged_pair"] = totals(observed.max(1))
    raw["privileged_minus_projected"] = raw["privileged_pair"]-raw["factual_projected"]
    return raw, indices[chosen], choices[rows, chosen]


def audit(study, train, dev, locked):
    files, rows = {}, {}
    for phase in ("fixed", "filters", "gru", "report"):
        path = OUT/f"crosscal_{study}_{phase}.json"
        files[phase] = C.F.sha(path)
        entry = json.loads(path.read_text())
        if study == "search":
            assert entry["tags"]["sources"] == X.signatures()
            assert entry["tags"]["lock"] == C.F.sha(X.LOCK)
        else:
            assert entry["tags"]["sources"] == P.provenance()
        rows[phase] = entry["result"]
    assert all(rows["report"]["hashes"][k] == files[k] for k in ("fixed", "filters", "gru"))
    if study == "search":
        probe, release = locked["selected"]["calibration"], locked["selected"]["delivery"]
    else:
        probe, release = P.CALIBRATION[study], P.RELEASE
    with X.setting(probe, release):
        _, y, x = P.compose(dev, "sensitivity", False)
        model = P.Independent(train, "sensitivity")
    names = {**rows["fixed"]["methods"], **rows["fixed"]["codes"], **rows["filters"]["fits"],
             **rows["gru"]["fits"]}
    report = rows["report"]
    means = report["paired"]
    for k, entry in names.items():
        expected = totals(values(y, np.asarray(entry["decisions"])))
        np.testing.assert_allclose(expected, means[k]["families"], rtol=0, atol=1e-12)
    check_intervals(means)
    label = report["strongest"]
    references = [label] if label in names else [f"{label}_{k}" for k in P.F.SEEDS]
    finite, memory = P.finite(model, x)
    np.testing.assert_array_equal(finite, names["finite"]["decisions"])
    np.testing.assert_array_equal(memory, names["finite"]["mem"])
    compare = [differences(y, finite, np.asarray(names[k]["decisions"])) for k in references]
    move = {k:np.mean([z[k] for z in compare], axis=0) for k in compare[0]}
    np.testing.assert_allclose(move["gained"]-move["lost"], means["finite_minus_strongest"]["families"],
                               atol=1e-12)
    raw, pair, out = project(model, x, y, finite)
    np.testing.assert_allclose(raw["privileged_pair"], means["pair_ceiling"]["families"], atol=1e-12)
    if label in {"single_gain", "coverage_goals"}:
        if label == "single_gain":
            priority = np.maximum(model.lut.max(1)-model.prior.max(0), 0.).mean(1)
            idx = C.select_by(priority[x & 31])
            stored = np.take_along_axis(x, idx, axis=1)
        else:
            stored = P.S.cover(x)
        np.testing.assert_array_equal(model.predict(stored).argmax(1), names[label]["decisions"])
        move["pair_changed"] = totals((np.sort(memory) != np.sort(stored)).any(1))
    move["projected_pair_changed"] = totals((np.sort(memory) != np.sort(np.take_along_axis(x, pair, 1))).any(1))
    raw.update(move)
    raw["recent"] = np.asarray(means["recent"]["families"])
    raw["full_minus_strongest"] = raw["factual_full"]-np.asarray(means[label]["families"])
    raw["finite_minus_one_step"] = raw["factual_finite"]-np.asarray(means["one_step"]["families"])
    raw["finite_minus_strongest"] = move["gained"]-move["lost"]
    stats = C.summarize(raw)
    check_intervals(stats)
    return dict(sources=files, control=label, calibration=probe, delivery=release,
                actions_rechecked=len(names)*y.shape[0]*5, intervals_rechecked=len(means)+len(stats),
                projection_indices=pair.tolist(), projection_actions=out.tolist(), paired=stats)


def sensitivity(rows):
    data = {}
    for group, records in (("all", rows), ("eligible", [r for r in rows if r["eligible"]])):
        result = dict(count=len(records), winners=dict(Counter(f["best"] for r in records for f in r["folds"])))
        mat = {key:np.array([[f[key] for f in r["folds"]] for r in records])
               for key in ("gap", "full_gap", "selection_cost", "history_gain", "recovery_gap")}
        np.testing.assert_allclose(mat["full_gap"]-mat["selection_cost"], mat["gap"], atol=1e-12)
        for key, a in mat.items():
            means = a.mean(1)
            result[key] = dict(median=float(np.median(means)), mean=float(means.mean()),
                               best=float(means.max()), lowest=float(means.min()),
                               ten_mean=int(np.sum(means >= .10-1e-12)),
                               ten_every_fold=int(np.sum(a.min(1) >= .10-1e-12)))
        data[group] = result
    return data


def main():
    train, a = P.F._archive("patches", "train")
    dev, b = P.F._archive("patches", "dev")
    locked = json.loads(X.LOCK.read_text())
    assert locked["selected"] == X.choose(locked["candidates"])
    result = dict(inputs=[a,b], lock=C.F.sha(X.LOCK), source=C.F.sha(__file__),
                  protocol=C.F.sha(OUT/"crosscal_diagnosis.md"),
                  sensitivity=sensitivity(locked["candidates"]), studies={})
    for case in ("near", "wide", "search"):
        entry = result["studies"][case] = audit(case, train, dev, locked)
        print(case, entry["control"], entry["actions_rechecked"], entry["intervals_rechecked"])
        for k, v in entry["paired"].items():
            print(k, np.round(100*np.asarray([v["mean"], *v["ci"]]),2))
    with (OUT/"crosscal_diagnosis.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
