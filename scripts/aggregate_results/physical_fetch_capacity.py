"""E4 retained-record budget at fixed FetchSlide Load probes, sensors and planner."""
from __future__ import annotations

from itertools import combinations
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_local_evidence as E
from scripts.aggregate_results.physical_fetch_audit import (
    CHECK, OUT, digest, hash_array, intervals, read, require, same,
)

BUDGETS = (1, 2, 4, 8)
FIXED = ("first", "fifo", "coverage", "random", "fastest", "medium_fast", "central", "high_octile")
CONTROLS = (*FIXED, "single_gain", "goal_cover")
METHODS = (*CONTROLS, "value", "project")


def rank(x, model, method):
    speed = (x >> 4).astype(int)
    if method == "single_gain":
        return model.gains[x].mean(2)
    if method == "fastest":
        return speed
    if method == "medium_fast":
        return -np.minimum(abs(speed-8), abs(speed-14))
    if method == "central":
        return -abs(speed-8)
    if method == "high_octile":
        return (x.astype(int) % 16)//2
    raise ValueError(method)


def retain(x, model, k, method):
    """Shared probe index only. All episode-specific state between probes is in mem."""
    n, length = x.shape
    require(1 <= k <= length and method in METHODS and x.dtype == np.uint8, "budget, mode or token")
    if k == length or method == "first":
        return x[:, :k].copy()
    if method == "coverage":
        grid = np.rint(np.linspace(0, length-1, k)).astype(int)
        return x[:, grid]
    mem = x[:, :k].copy()
    drops = np.array([np.delete(np.arange(k+1), i) for i in range(k+1)])
    rows = np.arange(n)
    rng = np.random.default_rng(191210)
    for i in range(k, length):
        new = x[:, i]
        if method == "random":
            slot = rng.integers(0, i+1, n)
            hit = slot < k
            mem[hit, slot[hit]] = new[hit]
            continue
        pool = np.column_stack((mem, new))
        if method == "fifo":
            mem = pool[:, 1:].copy()
            continue
        if method not in ("goal_cover", "project", "value"):
            order = np.argsort(-rank(pool, model, method), axis=1, kind="stable")[:, :k]
            mem = np.take_along_axis(pool, order, 1)
            continue
        choices = pool[:, drops]
        if method == "goal_cover":
            score = model.gains[choices].max(2).mean(2)
        else:
            p = model.predict(choices.reshape(-1, k))
            pred = p.reshape(n, k+1, *p.shape[1:])
            if method == "project":
                current = model.predict(pool)
                score = np.take_along_axis(current, pred.argmax(2), axis=1).mean(2)
            else:
                score = pred.max(2).mean(2)
        mem = choices[rows, score.argmax(1)]
    return mem


def privileged(x, y, model, k):
    """One retained subset for the entire late-goal distribution of each profile."""
    n, length = x.shape
    require(0 <= k <= length, "subset size")
    start, calls = perf_counter(), model.calls
    subsets = np.asarray(list(combinations(range(length), k)), dtype=int)
    count = comb(length, k)
    mem = x[:, subsets].reshape(n*count, k)
    actions = model.predict(mem).argmax(1).reshape(n, count, -1)
    table = np.take_along_axis(y, actions, axis=1).sum(2)
    idx = np.argmax(table, 1)
    wins = table[np.arange(n), idx]
    return wins/y.shape[2], dict(
        size=k, subsets=count, calls_per_stream=(model.calls-calls)/n,
        seconds=perf_counter()-start, choices=idx.tolist(), successes=wins.tolist(),
        ties=int(((table == wins[:, None]).sum(1) > 1).sum()), table_sha256=hash_array(table))


def evaluate(x, y, model, k, method):
    start, calls = perf_counter(), model.calls
    mem = x[:, :0] if k == 0 else retain(x, model, k, method)
    actions = model.predict(mem).argmax(1)
    elapsed = perf_counter()-start
    require(mem.shape == (len(x), k) and mem.dtype == np.uint8, "retained bytes")
    CHECK((mem[:, :, None] == x[:, None, :]).sum(2), np.ones_like(mem))
    require(not (np.diff(np.sort(mem, axis=1), axis=1) == 0).any(), "duplicate probe")
    scores = np.take_along_axis(y, actions[:, None], axis=1).mean((1, 2))
    receipt = dict(seconds=elapsed, calls_per_stream=(model.calls-calls)/len(x), bytes=k,
                   memory=mem.tolist(), choices=actions.tolist())
    return scores, receipt


def reproduce(x, model, raw, logs):
    source = read("local_evidence")
    require(source["source"] == digest(E.__file__) and source["protocol"] == digest(OUT/"local_evidence.md"),
            "changed local evidence source")
    stored = source["results"]["8"]["both"]
    for name in ("full", "recent", *METHODS):
        ref, observed = stored["logs"][name], logs[name]
        if name != "full":
            CHECK(observed["memory"], ref["memory"])
        CHECK(observed["choices"], ref["choices"])
        same(observed["calls_per_stream"], ref["calls_per_order"])
    mapping = {"privileged_pair": "privileged", **{k: k for k in (
        "full", "recent", *METHODS, "history_gain", "project_lead", "project_excess",
        "value_lead", "value_excess", "headroom")}}
    n = intervals({v: stored["metrics"][k] for k, v in mapping.items()}, raw)
    decisions, mem = E.C.reference(model, x)
    CHECK(mem, logs["project"]["memory"])
    CHECK(decisions, logs["project"]["choices"])
    return dict(matched_metrics=n, matched_controllers=2+len(METHODS), matched_actions=(2+len(METHODS))*decisions.size,
                independent_reference=True, sha256=digest(OUT/"local_evidence.json"))


def paired(profile):
    return profile.reshape(-1, 9).mean(1)


def run():
    train, dev = (E.L.data(s) for s in ("train", "dev"))
    require(not np.intersect1d(train["seed"], dev["seed"]).size, "split overlap")
    bins, _, train_y = E.L.inputs(train, train, True)
    x, y = E.samples(train, dev, True, 8)
    require(x.shape == (48*9, 8) and train_y.shape == (96*9, 16, 15)
            and y.shape == (len(x), 16, 15), "bank shape")
    require((np.diff(np.sort(x//16, 1), axis=1) > 0).all(), "repeated speeds")
    model = E.Local(bins, train_y)
    recent, log_recent = evaluate(x, y, model, 0, "recent")
    full, log_full = evaluate(x, y, model, 8, "first")
    ceilings, upper = [], {}
    for k in range(x.shape[1]+1):
        s, upper[k] = privileged(x, y, model, k)
        ceilings.append(s)
    CHECK(ceilings[0], recent)
    CHECK(ceilings[-1], full)
    result, cross = {}, {"recent": paired(recent)}
    for k in BUDGETS:
        logs = {"recent": log_recent, "full": log_full}
        raw = dict(recent=paired(recent), full=paired(full), history_gain=paired(full-recent),
                   privileged=paired(ceilings[k]), up_to_k=paired(np.maximum.reduce(ceilings[:k+1])))
        for method in METHODS:
            scores, logs[method] = evaluate(x, y, model, k, method)
            require((scores <= ceilings[k]).all(), "above privileged ceiling")
            if k == 8:
                CHECK(logs[method]["choices"], log_full["choices"])
                CHECK(scores, full)
            raw[method] = paired(scores)
        best = max(CONTROLS, key=lambda name: raw[name].mean())
        fixed = max(FIXED, key=lambda name: raw[name].mean())
        raw["headroom"] = raw["privileged"]-raw[best]
        raw["up_to_k_headroom"] = raw["up_to_k"]-raw[best]
        for name in ("project", "value"):
            raw[name+"_lead"] = raw[name]-raw[best]
            raw[name+"_excess"] = raw[name]-raw["recent"]-.70*raw["history_gain"]
        for key in (*CONTROLS, "full", "recent", "value"):
            raw["project_minus_"+key] = raw["project"]-raw[key]
        raw["privileged_minus_project"] = raw["privileged"]-raw["project"]
        metrics = E.C.summarize(raw)
        intervals(metrics, raw)
        if k == 2:
            check = reproduce(x, model, raw, logs)
        result[k] = dict(metrics=metrics, logs=logs, best=best, best_fixed=fixed,
                         recovery=float((raw["project"]-raw["recent"]).mean()/raw["history_gain"].mean()))
        for key in ("project", "single_gain", "goal_cover", "project_lead", "privileged"):
            cross[f"{key}_{k}"] = raw[key]
    deltas = {"recent": cross["recent"]}
    for k in (1, 4, 8):
        for name in ("project", "single_gain", "goal_cover", "project_lead", "privileged"):
            deltas[f"{name}_{k}_minus_2"] = cross[f"{name}_{k}"]-cross[f"{name}_2"]
    changes = E.C.summarize(deltas)
    intervals(changes, deltas)
    files = [Path(__file__), Path(E.__file__), Path(E.L.__file__), Path(E.C.__file__), OUT/"capacity.md",
             OUT/"load_train.json", OUT/"load_dev.json", OUT/"local_evidence.md"]
    return dict(results=result, changes=changes, privileged=upper, reproduction=check, numpy=np.__version__,
                hashes={p.name: digest(p) for p in files}, tokens=hash_array(x), outcomes=hash_array(y),
                inputs=dict(training_bins=hash_array(bins), training_success=hash_array(train_y)))


def render(receipt):
    results = receipt["results"]
    winner = max(results, key=lambda k: results[k]["metrics"]["project_lead"]["mean"])
    lead = 100*results[winner]["metrics"]["project_lead"]["mean"]
    shortfall = 10-100*results[4]["metrics"]["up_to_k_headroom"]["mean"]
    budget_note = ("Every budget missed the 10-point development criterion." if lead < 10
                   else "An apparent 10-point lead needs the remaining E3 control panel.")
    def ci(row):
        return "{:.2f} [{:.2f}, {:.2f}]".format(*(100*t for t in (row["mean"], *row["ci"])))
    def pct(m, k):
        return f'{100*m[k]["mean"]:.2f}'
    rows = [
        "# FetchSlide Load · one to eight retained probes", "",
        f"The best projection lead among the four budgets was {lead:.2f} percentage points at K = {winner}. "
        f"{budget_note} Larger memories helped the "
        "simple rules catch up. The strongest rule at K = 4 nearly matched the full history.",
        "", "[Protocol](capacity.md) · [Paired measurements and action logs](capacity.json)", "",
        "## Task success by memory budget", "",
        "Same 48 development families, eight calibration probes, two sensor channels, 15 late goals "
        "and frozen world model throughout. Each retained record costs one byte, including its speed. "
        "Success is a percentage. The best fixed rule excludes gain scoring.",
        "", "| Bytes | Best fixed | Individual gain | Goal coverage | Value | Projection | Full |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for k, z in results.items():
        m = z["metrics"]
        fields = (z["best_fixed"], "single_gain", "goal_cover", "value", "project", "full")
        rows.append(f"| {k} | "+" | ".join(pct(m, name) for name in fields)+" |")
    rows.extend(["", f'The recent-only score was {pct(results[1]["metrics"], "recent")}%. '
                 "The central-speed rule was the strongest fixed "
                 "rule at K = 1, 2 and 4. At K = 8 all rules kept every probe. At K = 1 individual gain and "
                 "goal coverage differ only in how they break ties.", "",
                 "## Can retention alone clear the simple controls?", "",
                 "Lead is projection success minus the best included rule. The two ceiling columns show "
                 "the same difference for a privileged choice shared across all goals of each profile. "
                 "They bound the frozen planner with subsets of recorded probes. All differences are "
                 "percentage points with paired 95% intervals across whole families.", "",
                 "| Bytes | Best rule | Projection lead | Exact K ceiling lead | Up to K ceiling lead |",
                 "|---:|---|---:|---:|---:|"])
    for k, z in results.items():
        m = z["metrics"]
        best = dict(single_gain="Individual gain", goal_cover="Goal coverage", first="All tied")[z["best"]]
        rows.append(f'| {k} | {best} | {ci(m["project_lead"])} | {ci(m["headroom"])} | '
                    f'{ci(m["up_to_k_headroom"])} |')
    rows.extend(["", "Even with access to realized outcomes, no shared subset at K = 4 or 8 clears "
                 "10 points on these development families. At K = 4 the up-to-K ceiling misses by "
                 f"only {shortfall:.2f} points. This is a statement about the re-used sample. At K = 1 or 2 there "
                 "is mathematical room, but the privileged calculation can exploit unobservable outcomes "
                 "and recover discarded evidence. Its score may be unattainable by a causal policy.",
                 "", "## Recovery and evaluation cost", "",
                 "Recovery is the fraction of the full-history gain over recent-only retained by projection. "
                 "The margin is projection success minus the 70% recovery threshold in percentage points. "
                 "Calls count world-model evaluations per profile, including the final decision. Unbatched "
                 "call counts and measured batched time answer different compute questions.",
                 "", "| Bytes | Recovery | Recovery margin | Projection calls | Value calls | Rule calls |",
                 "|---:|---:|---:|---:|---:|---:|"])
    for k, z in results.items():
        calls = [z["logs"][key]["calls_per_stream"] for key in ("project", "value", "goal_cover")]
        rows.append(f'| {k} | {100*z["recovery"]:.1f}% | {ci(z["metrics"]["project_excess"])} | '
                    + " | ".join(str(int(c)) for c in calls)+" |")
    check = receipt["reproduction"]
    rows.extend(["", f'The K = 2 replay reproduced {check["matched_actions"]:,} action choices from '
                 f'{check["matched_controllers"]} controllers, all their stored memories, and '
                 f'{check["matched_metrics"]} paired metrics from the original screen. A second '
                 "implementation reproduced projection actions and memory. All K = 8 actions matched "
                 "full history exactly. The JSON includes measured inference times and action logs.",
                 "", "This is a budget diagnostic. Recurrent, system-identification and reactive controls "
                 "were outside this sweep. No task qualifies from it. Intervals use 20,000 draws at "
                 "seed 191223 and hold the selected rule fixed.", "",
                 "Reproduce from the repository root with the local NumPy environment.", "",
                 "```sh", "export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
                 "/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetch_capacity.py",
                 "```", ""])
    return "\n".join(rows)


def main():
    receipt = run()
    report = render(receipt)
    path = OUT/"capacity.json"
    if path.exists():
        old = read("capacity")
        new = json.loads(json.dumps(receipt, allow_nan=False))
        for archive in (old, new):
            for row in archive["privileged"].values():
                row.pop("seconds")
            for r in archive["results"].values():
                for row in r["logs"].values():
                    row.pop("seconds")
        require(old == new, "budget audit changed")
    else:
        with path.open("x") as handle:
            json.dump(receipt, handle, allow_nan=False)
    path = OUT/"capacity_report.md"
    if path.exists():
        require(path.read_text() == report, "budget report changed")
    else:
        with path.open("x") as handle:
            handle.write(report)
    print(report)


if __name__ == "__main__":
    main()
