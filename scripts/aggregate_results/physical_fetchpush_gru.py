"""Repeat the primary two-byte GRU and fill all FetchPush insert sensitivity cells."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from scripts.aggregate_results import physical_fetchpush_insert as I
from scripts.aggregate_results.physical_fetch_audit import CHECK, digest, hash_array, require, same

OUT, ROOT = I.OUT, I.L.ROOT
SENSORS = ("coarse", "yaw")
RULES = ("fifo", "first", "coverage", "random", "fastest", "single_gain", "goal_cover",
         "target_ids", "packed75", "packed")


def archive(name):
    result = json.loads((OUT/f"{name}.json").read_text())
    for relative, value in result["hashes"].items():
        require(digest(ROOT/relative) == value, f"{name} provenance mismatch for {relative}")
    return result


def prepare(bank, d, r, sensor):
    labelled = I.expand(I.R.relabel(bank, d, r))
    if sensor == "coarse":
        labelled["distance"] = np.where(labelled["distance"] < d*.001, 0., .10)
    x = I.Q.tokens(labelled, sensor)
    y = labelled["pose"].reshape(-1, 16, 5)
    CHECK(x >> 4, bank["sequence"][:, :8].repeat(27, axis=0))
    safe = ~bank["violation"] & (bank["tilt"] <= 10)
    inside = bank["distance"] < d*.001
    CHECK(y, ((safe & inside)[..., None] & (bank["yaw_error"] <= r)).reshape(-1, 16, 5))
    if sensor == "coarse":
        code = 5*np.where(safe, 1+inside, 0)+bank["yaw_error"].argmin(-1)
    else:
        code = np.where(safe, np.rint(bank["yaw"]/7.5).clip(-7, 7)+7, 15)
    code = code.reshape(-1, 16).astype(np.uint8)
    CHECK(x & 15, np.take_along_axis(code, x >> 4, axis=1))
    return code, x, y


def fit(args):
    # The local physics venv inherits Python from pretrain but excludes its site-packages.
    sys.path.append(str(Path(sys.base_prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"
                        /"site-packages"))
    from scripts.evaluate import physical_fetch_gru as G

    seed, tx, yt, x = args
    r = G.fit(tx, yt, x, seed=seed, epochs=60)
    actions, state, scores = (r.pop(name) for name in ("decisions", "state", "scores"))
    CHECK(scores.argmax(1), actions)
    require(state.dtype == np.uint8 and state.shape == (1296, 2) and r["bytes"] == 2
            and r["updates"] == 2460 and r["writes"] == 1296*8 and r["threads"] == 1
            and r["batch_size"] == 64 and r["action_tables"] == 1296, "GRU configuration")
    return dict(fit=r, actions=actions.tolist(), memory=state.tolist(), scores_sha256=hash_array(scores))


def summarize_profiles(success):
    require(success.shape == (48*27, 5), "profile and goal layout")
    return success.mean(1).reshape(48, 3, 9).mean(2).mean(1)


def score(y, actions):
    action = np.asarray(actions)
    require(action.shape == (len(y), 5) and action.min() >= 0 and action.max() < 16, "command bounds")
    result = y[np.arange(len(y))[:, None], action, np.arange(5)]
    rates = summarize_profiles(result)
    same(rates, I.Q.scoring(y, action).reshape(48, 27).mean(1))
    return rates


def observable_bound(x, counts, achieved):
    """Maximize after pooling across indistinguishable histories and all five goals."""
    streams, ix, size = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    ix = ix.reshape(-1)
    total = np.zeros((len(streams), 37), np.int64)
    np.add.at(total, ix, counts)
    best = total.argmax(1)
    wins = counts[np.arange(len(x)), best[ix]]
    maximum = total.max(1)
    CHECK(np.bincount(ix, weights=wins), maximum)
    require((maximum >= np.bincount(ix, weights=achieved.sum(1))).all(), "below projection")
    require((wins <= counts.max(1)).all(), "above profile-specific upper bound")
    # Every complete input stream contains the ordered command tags. Check support
    # before using within-fixture homogeneity of the group maximum for the bootstrap.
    tags = x[:, :] >> 4
    CHECK(tags, tags[::27].repeat(27, axis=0))
    require(len(np.unique(tags[::27], axis=0)) == 48, "cross-fixture history overlap")
    fixture = np.arange(len(x))//27
    owner = np.zeros(len(streams), dtype=int)
    owner[ix] = fixture
    CHECK(owner[ix], fixture)
    by_fixture = wins.reshape(48, 27).sum(1)
    CHECK(np.bincount(owner, weights=maximum), by_fixture)
    # Re-form and maximize each group's summed rewards for every possible
    # resampling multiplicity. Absent groups have zero objective for all subsets.
    lookup = (np.arange(49)[:, None, None]*total[None]).max(2)
    indices = np.random.default_rng(191223).integers(0, 48, (20000, 48))
    mult = np.bincount((indices+48*np.arange(len(indices))[:, None]).ravel(),
                       minlength=48*len(indices)).reshape(-1, 48)
    fixed = mult @ by_fixture
    remax = np.empty_like(fixed)
    for lo in range(0, len(fixed), 256):
        block = mult[lo:lo+256, owner]
        remax[lo:lo+len(block)] = lookup[block, np.arange(len(streams))].sum(1)
    CHECK(fixed, remax)
    info = dict(unique=len(streams), repeated=int((size > 1).sum()), largest=int(size.max()),
                disjoint_fixtures=True, fixed_vs_recomputed_max_wins=int(abs(fixed-remax).max()),
                score_counts=by_fixture.tolist(), choices=best[ix].tolist(), groups=ix.tolist(),
                missed_versus_profile=int(counts.max(1).sum()-maximum.sum()), total=int(len(x)*5))
    return info, remax/(len(x)*5), mult


def replay(model, x, y, history):
    """Verify every projection decision and the privileged common-subset bound."""
    actions, memory = I.C.reference(model, x)
    CHECK(actions, history["logs"]["project"]["actions"])
    CHECK(memory, history["logs"]["project"]["memory"])
    wins = []
    for size in range(3):
        subsets = np.array(list(combinations(range(8), size)), dtype=int)
        v = x[:, subsets].reshape(len(x)*len(subsets), size)
        p = model.predict(v).argmax(1).reshape(len(x), len(subsets), 5)
        if size == 2:
            CHECK(model.predict(v[:, ::-1]).argmax(1), p.reshape(-1, 5))
        wins.append(np.take_along_axis(y, p, axis=1).sum(2))
    counts = np.concatenate(wins, axis=1)
    require(counts.shape == (1296, 37), "subset enumeration")
    optimum = counts.max(1)
    chosen = np.take_along_axis(y, actions[:, None, :], axis=1)[:, 0]
    require((optimum >= chosen.sum(1)).all(), "privileged bound")
    best = optimum.reshape(48, 27).mean(1)/5
    same(best, history["scores"]["privileged"]["families"])
    group, boot, weights = observable_bound(x, counts, chosen)
    return (dict(choices=counts.argmax(1).tolist(), optimum=optimum.tolist(), sha256=hash_array(counts),
                 observable=group), boot, weights)


def verify_primary(old, new):
    for key in ("actions", "memory"):
        CHECK(old[key], new[key])
    for k, v in old["fit"].items():
        if k not in ("seconds", "inference_seconds", "train_seconds"):
            require(v == new["fit"][k], "primary fit mismatch for "+k)


def run_cell(pool, a, b, d, r, sensor, history):
    require(history["independent_families"] == 48, "development grouping")
    bins, tx, yt = prepare(a, d, r, sensor)
    _, x, y = prepare(b, d, r, sensor)
    jobs = {s: pool.submit(fit, (s, tx, yt, x)) for s in I.Q.SEEDS}
    old = {k: np.array(row["families"]) for k, row in history["scores"].items()}
    for k, row in history["logs"].items():
        same(score(y, row["actions"]), old[k])
    I.K.intervals(history["scores"], old)
    ceiling, boot, weights = replay(I.Q.Model(bins, yt), x, y, history)
    raw = {k: old[k] for k in ("recent", "full", "project", "privileged", *RULES)}
    logs = {}
    primary = (d, r) == I.CASES[0]
    for seed, future in jobs.items():
        key = f"gru_{seed}"
        record = logs[key] = future.result()
        raw[key] = score(y, record["actions"])
        if primary:
            verify_primary(history["logs"][key], record)
            same(raw[key], old[key])
    raw["gru"] = np.mean([raw[f"gru_{s}"] for s in I.Q.SEEDS], 0)
    if primary:
        same(raw["gru"], old["gru"])
    previous = max((*RULES, "gru") if primary else RULES, key=lambda k: raw[k].mean())
    require(previous == history["best"], "archived control ranking")
    best = max((*RULES, "gru"), key=lambda k: raw[k].mean())
    raw["prior_control"] = raw[previous]
    raw["best"] = raw[best]
    for k in ("project", "privileged"):
        for target in ("gru", "best", "prior_control"):
            raw[k+"_minus_"+target] = raw[k]-raw[target]
        for seed in I.Q.SEEDS:
            raw[f"{k}_minus_gru_{seed}"] = raw[k]-raw[f"gru_{seed}"]
    same(raw["project_minus_prior_control"], old["lead"])
    same(raw["privileged_minus_prior_control"], old["upper_lead"])
    raw["gru_minus_prior_control"] = raw["gru"]-raw["prior_control"]
    raw["upper_margin"] = raw["privileged_minus_best"]-.10
    info = ceiling["observable"]
    raw["observable"] = np.asarray(info["score_counts"])/(27*5)
    raw["observable_minus_best"] = raw["observable"]-raw["best"]
    raw["observable_minus_gru"] = raw["observable"]-raw["gru"]
    raw["privileged_minus_observable"] = raw["privileged"]-raw["observable"]
    remax = boot-weights @ raw["best"]/48
    controls = np.column_stack([raw[key] for key in (*RULES, "gru")])
    reselect = boot-(weights @ controls).max(1)/48
    info.update(recomputed_ci=np.percentile(remax, [2.5, 97.5]).tolist(),
                reselected_control_ci=np.percentile(reselect, [2.5, 97.5]).tolist())
    metrics = I.C.summarize(raw)
    I.K.intervals(metrics, raw)
    same(info["recomputed_ci"], metrics["observable_minus_best"]["ci"])
    if primary:
        for k in ("gru", *(f"gru_{s}" for s in I.Q.SEEDS)):
            same(metrics[k]["ci"], history["scores"][k]["ci"])
    return dict(scores=metrics, logs=logs, best=best, previous=previous, primary_reproduced=primary,
                subset=ceiling, hashes=dict(train=hash_array(tx), labels=hash_array(yt),
                                             dev=hash_array(x), evaluation=hash_array(y)))


def run():
    archive("scores")
    saved = {k: archive(f"insert_{k}_scores")["results"] for k in SENSORS}
    a, b = I.bank("train"), I.bank("dev")
    CHECK(a["seed"], np.arange(40500, 40596))
    CHECK(b["seed"], np.arange(40600, 40648))
    results = {}
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for d, r in I.CASES:
            case = f"{d}_{r}"
            results[case] = {}
            for sensor in SENSORS:
                rec = run_cell(pool, a, b, d, r, sensor, saved[sensor][case])
                results[case][sensor] = rec
                print(case, sensor, rec["best"], {k: round(rec["scores"][k]["mean"]*100, 3)
                      for k in ("gru", "project", "privileged", "project_minus_best",
                                "privileged_minus_best")}, flush=True)
    files = [Path(__file__), Path(I.__file__), Path(I.Q.__file__), Path(I.R.__file__),
             ROOT/"scripts/evaluate/physical_fetch_gru.py", OUT/"scores.json", OUT/"controls.md",
             OUT/"protocol.md", OUT/"insert.md", *(OUT/f"insert_{k}_scores.json" for k in SENSORS)]
    return dict(results=results, hashes={str(p.relative_to(ROOT)): digest(p) for p in files},
                numpy=np.__version__, seeds=I.Q.SEEDS, bootstrap_seed=191223, draws=20000, fixtures=48)


def render(receipt):
    def ci(m, key):
        v = m[key]
        return "{:.2f} [{:.2f}, {:.2f}]".format(*(100*x for x in (v["mean"], *v["ci"])))

    def pct(m, key):
        return f'{100*m[key]["mean"]:.2f}'

    results = receipt["results"]
    focus = results["50_5"]["coarse"]
    s = focus["scores"]
    matched = focus["subset"]["observable"]
    name = {"gru": "GRU", "goal_cover": "Goal coverage"}
    count = sum(row["scores"]["upper_margin"]["mean"] >= 0
                for group in results.values() for row in group.values())
    rows = [
        "# FetchPush · two-byte recurrent control across all insert tolerances", "",
        f'At **50 mm / 5° with the coarse sensor**, projection scores {pct(s, "project")}% and the GRU '
        f'{pct(s, "gru")}%, a paired lead of **{ci(s, "project_minus_gru")} points**. The earlier '
        f'{pct(s, "privileged_minus_prior_control")}-point upper margin falls to '
        f'{pct(s, "privileged_minus_best")} with the GRU and to **{ci(s, "observable_minus_best")}** '
        "when a selector must treat identical histories consistently. The tighter point estimate is below "
        "the E3 target of 10 points. Its interval still includes 10.",
        "", "[Insert design](insert.md) · [Controls](controls.md) · [Paired scores and actions](gru.json)", "",
        "## Recurrent performance and available margin", "",
        "Success is a percentage. Differences are percentage points with paired 95% whole-fixture intervals. "
        "The upper bound uses true outcomes to pick a shared subset of zero, one or two records for all five "
        "late goals under the same empirical decoder. It bounds selectors of those records. A learned "
        "recurrent state has its own decision head and need not obey that bound.", "",
        "| mm / ° | Sensor | Projection | GRU | Upper bound | Best control | Projection − best | Upper − best |",
        "|---|---|---:|---:|---:|---|---:|---:|"]
    for case, group in results.items():
        for sensor, rec in group.items():
            v = rec["scores"]
            rows.append(f'| {case.replace("_", " / ")} | {sensor} | {pct(v, "project")} | {pct(v, "gru")} | '
                        f'{pct(v, "privileged")} | {name.get(rec["best"], rec["best"])} | '
                        f'{ci(v, "project_minus_best")} | {ci(v, "privileged_minus_best")} |')
    rows.extend(["", f"Under the original bound, {count} of 8 point estimates leave at least 10 points. "
                 "The primary comparison remains 50 mm / 10°. The following tighter calculation is an "
                 "exploratory E3 check prompted by the remaining 50 mm / 5° cell.",
                 "", "## Pool identical observations before maximizing", "",
                 "Let xᵢ be the complete ordered stream of eight tagged bytes for physical profile i. "
                 "The selector has neither the resting geometry nor the requested goal during writing. "
                 "The goal arrives after the last write. For a subset S of at most two trial indices, "
                 "let Wᵢ(S) count successful goals among all five under the same frozen decoder. There are "
                 "37 choices, including the empty subset. The decoder is invariant to the order of the two "
                 "retained trials. Both bounds use all realized outcomes.", "",
                 r"* Original upper bound $U_{\rm profile}=\frac{1}{6480}\sum_i \max_{|S|\le 2} W_i(S)$. "
                 "This permits different choices for "
                 "physically distinct profiles that produce the same observations.", "",
                 r"* Shared-history upper bound $U_{\rm shared}=\frac{1}{6480}\sum_x \max_{|S|\le 2} "
                 r"\sum_{i\,\colon\,x_i=x} W_i(S)$. All candidates are scored across the same profiles and all goals "
                 "before choosing one subset for that history.", "",
                 "Any deterministic causal selector of the observed records must make the same final "
                 "choice for identical input streams. With internal randomness independent of hidden "
                 "physics, expected wins are a convex combination of the pooled subset totals and hence "
                 "cannot exceed their maximum. This remains an optimistic bound since it allows seeing the "
                 "entire stream before choosing and retrieving discarded trials. It applies only to this "
                 "token interface and subset decoder.", "",
                 f'For 50 mm / 5° coarse, {matched["unique"]:,} streams are distinct among 1,296 profiles. '
                 f'{matched["repeated"]} streams occur more than once. Pooling removes '
                 f'{matched["missed_versus_profile"]} of 6,480 profile-goal successes from the upper bound.',
                 "", "| mm / ° | Sensor | Distinct streams | Shared-history upper (%) | Upper − best (pp) |",
                 "|---|---|---:|---:|---:|"])
    for case, group in results.items():
        for sensor, rec in group.items():
            info = rec["subset"]["observable"]
            v = rec["scores"]
            rows.append(f'| {case.replace("_", " / ")} | {sensor} | {info["unique"]:,} | {pct(v, "observable")} | '
                        f'{ci(v, "observable_minus_best")} |')
    low, high = matched["reselected_control_ci"]
    rows.extend(["", "The first eight command IDs identify distinct orders across the 48 setups. Every identical "
                 "history group therefore lies within one setup. In a whole-setup resample every member of that "
                 "group receives the same multiplicity w. For w ≥ 0, maxₛ w·W(S) = w·maxₛ W(S). "
                 "Recomputing the pooled maximum for each of 20,000 draws changed zero wins compared with "
                 "holding the fitted choices fixed. For 50 mm / 5° coarse both procedures give the interval "
                 f'[{100*matched["recomputed_ci"][0]:.2f}, {100*matched["recomputed_ci"][1]:.2f}] pp. '
                 f'Reselecting the strongest control within each draw gives [{100*low:.2f}, {100*high:.2f}] pp. '
                 "Maximization can be nonregular near ties. This equivalence follows from this sample's support "
                 "and resampling unit. These percentile ranges describe development sensitivity without "
                 "guaranteeing population coverage or a pass on new setups.",
                 "", "## Seed checks and direct comparisons", "",
                 "| mm / ° | Sensor | Seed 17 | Seed 29 | Seed 43 | Projection − GRU | Upper − GRU |",
                 "|---|---|---:|---:|---:|---:|---:|"])
    for case, group in results.items():
        for sensor, rec in group.items():
            v = rec["scores"]
            seeds = " | ".join(pct(v, f"gru_{j}") for j in receipt["seeds"])
            rows.append(f'| {case.replace("_", " / ")} | {sensor} | {seeds} | '
                        f'{ci(v, "project_minus_gru")} | {ci(v, "privileged_minus_gru")} |')
    rows.extend(["", "Both 50 mm / 10° primary cells were retrained from their original seeds. "
                 "All 38,880 primary command decisions and 7,776 two-byte final states matched exactly. "
                 "Training settings, paired scores and intervals also matched. Projection memories, commands "
                 "and all 37 possible subsets were rechecked for every cell.",
                 "", "All 24 fits used eight tagged calibration records and a two-byte recurrent state, "
                 "60 epochs, 2,460 updates and 11,944 shared parameters. Training used the same 96 setups. "
                 "The yaw sensor quantizes yaw at 7.5° and marks invalid trials. The coarse sensor pairs "
                 "the nearest yaw category with displacement status using the specified radius for that row. "
                 "Neither sees the requested yaw before writing.",
                 "", "Each result averages successes of individually deployed models across the three seeds. "
                 "The paired intervals resample the 48 independent setups 20,000 times at seed 191223, keeping "
                 "each setup's 27 physical variants and five goals together. They condition on the trained "
                 "models and selected control. The primary tolerance remains 50 mm / 10°. Other rows are "
                 "sensitivity checks on reused development data. No confirmation case or learned selector was used.",
                 "", "## Reproduce from the repository root", "", "```sh",
                 "export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
                 "/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetchpush_gru.py",
                 "```", ""])
    return "\n".join(rows)


def main():
    data = run()
    report = render(data)
    path = OUT/"gru.json"
    if path.exists():
        previous = json.loads(path.read_text())
        current = json.loads(json.dumps(data, allow_nan=False))
        for record in (previous, current):
            for group in record["results"].values():
                for result in group.values():
                    for fit in result["logs"].values():
                        for field in ("seconds", "train_seconds", "inference_seconds"):
                            fit["fit"].pop(field)
        require(previous == current, "recurrent scores changed")
    else:
        with path.open("x") as f:
            json.dump(data, f, allow_nan=False)
    path = OUT/"gru.md"
    if path.exists():
        require(path.read_text() == report, "recurrent report changed")
    else:
        with path.open("x") as f:
            f.write(report)


if __name__ == "__main__":
    main()
