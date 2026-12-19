"""Replay the crossed-load FetchSlide intervention and check a two-byte recurrent baseline.

Run with the torch interpreter first and pass its stdout to the physics interpreter:
    python physical_fetch_load_audit.py --gru | python physical_fetch_load_audit.py --audit
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from scripts.aggregate_results import physical_fetch_audit as A
from scripts.aggregate_results import physical_fetch_load as E
from scripts.aggregate_results.physical_fetch_audit import (
    CHECK, OUT, ROOT, WORK, digest, hash_array, read, require, same,
)

GOALS = np.array([[x, y, 0.] for x in A.GOALS for y in (-.035, 0., .035)])
SEEDS = {"train": 23100, "dev": 23300}
REPLAY_SEEDS = {"train": 720341, "dev": 720342}
MODES = ("both", "axial")
GRU = ROOT/"scripts/evaluate/physical_fetch_gru.py"


def bank(split):
    receipt = read("load_"+split)
    path = WORK/f"load_{split}.npz"
    files = [path, *(ROOT/f"scripts/evaluate/physical_fetch_{k}.py" for k in ("load", "patches", "launch")),
             OUT/"load.md"]
    require(receipt["hashes"] == [digest(p) for p in files], "provenance")
    n, start = A.N[split], SEEDS[split]
    require(receipt["n"] == n and receipt["split"] == split and receipt["seed"] == start
            and receipt["shots"] == n*9*17 and receipt["repeats"] == n*9, "split")
    CHECK(receipt["goals"], GOALS)
    with np.load(path, allow_pickle=False) as src:
        d = dict(src)
    CHECK(d["seed"], np.arange(start, start+n))
    CHECK(d["insert"], np.tile([-.016, 0., .016], (n, 3)))
    CHECK(d["mu"], d["mu"][:, ::3].repeat(3, 1))
    CHECK(np.sort(d["sequence"], 1), np.tile(np.arange(16), (n, 1)))
    CHECK(d["recent"], d["history"][:, -1:].repeat(9, 1))
    require(d["trace"].shape == (n, 9, 16, 26, 10) and d["success"].shape == (n, 9, 16, 15)
            and d["success"].dtype == bool and all(np.isfinite(z).all() for z in d.values()), "bank")
    return d


def check_outcomes(d, model):
    t = d["trace"]
    speed = A.SPEEDS[:, None]
    drive = np.where(speed*np.arange(1, 27) <= 4.45+1e-12, speed, 0.)
    CHECK(t[..., 9], np.broadcast_to(drive, t[..., 9].shape))
    same(np.square(t[..., 9]).sum(-1), d["effort"])
    table = model.body("table0")
    half = model.geom(table.geomadr[0]).size[:2]
    pos = t[..., 3:6]
    invalid = ((np.abs(pos[..., :2]-table.pos[:2]) > half).any(-1) | (pos[..., 2] < .39)).any(-1)
    CHECK(invalid, d["violation"])
    CHECK(t[..., -1, 3:9], d["end"])
    vec = pos[..., -1, :]-d["recent"][:, :, None, 3:]
    CHECK(vec[..., 0], d["dx"])
    dist = np.sqrt(np.square(vec[..., None, :]-GOALS).sum(-1))
    CHECK(dist, d["distance"])
    CHECK((dist < .05) & ~invalid[..., None], d["success"])


def check_mass(e, offset):
    b, obj = e.model.body("object0"), e.data.body("object0")
    CHECK(e.model.geom("object0").size, [.025, .02, 0.])
    require(e.model.body_sameframe[b.id] == 0 and b.mass[0] == 2, "mass or frame flag")
    centers = np.array([[0., 0., 0.], [0., offset, 0.]])
    com = centers.mean(0)
    inertia = np.zeros((3, 3))
    for radius, shift in zip((.025, .008), centers-com):
        transverse = (3*radius**2+.04**2)/12
        inertia += np.diag([transverse, transverse, radius**2/2])
        inertia += (shift @ shift)*np.eye(3)-np.outer(shift, shift)
    CHECK(b.ipos, com)
    same(inertia, np.diag(b.inertia))
    same(obj.ximat, obj.xmat)
    actual = obj.xmat.reshape(3, 3).T @ (obj.xipos-obj.xpos)
    residual = float(np.linalg.norm(actual-com))
    require(residual < 1e-13, "inertial displacement")
    return residual


def replay(d, split):
    from scripts.evaluate import physical_fetch_load as M

    L = M.L
    e = L.env()
    CHECK(L.SPEEDS, A.SPEEDS)
    require(e.n_substeps == 20 and e.model.opt.timestep == .002 and e.distance_threshold == .05,
            "FetchSlide simulator settings")
    check_outcomes(d, e.model)
    ids, worst = [], 0.
    rng = np.random.default_rng(REPLAY_SEEDS[split])
    for i, seed in enumerate(d["seed"].tolist()):
        M.load(e, 0.)
        e, row = M.P.setup(seed)
        for name in ("initial", "history", "state", "sequence", "seed"):
            CHECK(row[name], d[name][i])
        CHECK(row["mu"][:3].repeat(3, 0), d["mu"][i])
        state, recent = row["state"], row["history"][-1]
        for j in reversed(range(9)):
            offset = d["insert"][i, j]
            M.restore(e, state, recent, d["mu"][i, j], offset)
            CHECK(L.snapshot(e), state)
            CHECK(L.sensor(e), recent)
            worst = max(worst, check_mass(e, offset))
            k = (seed+3*j+int(rng.integers(1, 16))) % 16
            require(k != (seed+3*j) % 16, "reused launch")
            shot = L.shot(e, state, A.SPEEDS[k])
            worst = max(worst, check_mass(e, offset))
            for name in ("trace", "effort", "end", "violation", "dx"):
                CHECK(shot[name], d[name][i, j, k])
            dist = np.linalg.norm(shot["end"][:3]-recent[3:]-GOALS, axis=1)
            CHECK(dist, d["distance"][i, j, k])
            CHECK((dist < .05) & (not shot["violation"]), d["success"][i, j, k])
            ids.append((seed, j, k))
    require(len(set(ids)) == 9*A.N[split], "missing replay")
    return dict(launches=len(ids), rng_seed=REPLAY_SEEDS[split], max_com_error_m=worst,
                versions=[L.gym.__version__, L.gr.__version__, L.mj.__version__, np.__version__],
                counts=np.bincount(np.array(ids)[:, 2], minlength=16).tolist(),
                replay_ids=hash_array(np.asarray(ids, dtype="<i8")), all_rows=int(d["dx"].size),
                success_terms=int(d["success"].size), violations=int(d["violation"].sum()),
                receipt=digest(OUT/f"load_{split}.json"), hashes=read("load_"+split)["hashes"],
                fields={k: hash_array(v) for k, v in d.items()})


def encode(train, d, lateral):
    def displacement(b):
        return b["end"][..., :3]-b["recent"][:, :, None, 3:]
    cuts = np.quantile(displacement(train)[..., 0].reshape(-1, 16), np.arange(1, 8)/8, axis=0).T
    moves = displacement(d)
    code = 2*(moves[..., 0, None] >= cuts).sum(-1)
    if lateral:
        code += moves[..., 1] >= 0
    idx = d["sequence"][:, :8].repeat(9, 0)
    low = np.take_along_axis(code.reshape(-1, 16), idx, axis=1)
    x = ((idx << 4) | low).astype(np.uint8)
    CHECK(x >> 4, idx)
    CHECK(x & 15, low)
    return code.reshape(-1, 16), x, cuts


def fit():
    from scripts.evaluate import physical_fetch_gru as G

    a, b = (bank(split) for split in SEEDS)
    require(not np.intersect1d(a["seed"], b["seed"]).size, "split overlap")
    y = a["success"].reshape(-1, 16, 15)
    results = {}
    for mode in MODES:
        _, tx, cuts = encode(a, a, mode == "both")
        _, dx, _ = encode(a, b, mode == "both")
        fits = {}
        for seed in A.F.SEEDS:
            run = G.fit(tx, y, dx, seed=seed)
            scores = run.pop("scores")
            CHECK(scores.argmax(1), run["decisions"])
            require(run["state"].shape == (len(dx), 2) and run["state"].dtype == np.uint8
                    and run["bytes"] == 2 and run["updates"] == 840, "GRU budget")
            run["scores_sha256"] = hash_array(scores)
            for key in ("decisions", "state"):
                run[key] = run[key].tolist()
            fits[str(seed)] = run
        results[mode] = dict(fits=fits, train=hash_array(tx), dev=hash_array(dx),
                             labels=hash_array(y), cuts=cuts.tolist())
    return dict(modes=results, source=digest(__file__), model=digest(G.__file__), numpy=np.__version__)


def factors(y):
    g = len(y)
    grid = y.reshape(g, 3, 3, 16, 15)
    groups = {"joint": y, "mass": grid.reshape(-1, 3, 16, 15),
              "track": grid.swapaxes(1, 2).reshape(-1, 3, 16, 15)}
    raw, ties = {}, {}
    for k, z in groups.items():
        t = A.ties(z)
        if k == "joint":
            raw.update(ceiling=t["ceiling"], best_common=t["best_common"])
        raw[k+"_no_common"] = t["no_shared_optimum"].reshape(g, -1).mean(1)
        raw[k+"_changed"] = (z.any(1) ^ z.all(1)).reshape(g, -1).mean(1)
        raw[k+"_gain"] = (t["ceiling"]-t["best_common"]).reshape(g, -1).mean(1)
        ties[k] = {name: value for name, value in t.items() if not isinstance(value, np.ndarray)}
    for name, val in E.factors(y).items():
        same(raw[name], val)
    return raw, ties


def taken(y, decisions):
    p = np.asarray(decisions)
    require(p.shape == (len(y), 15) and p.dtype.kind in "iu" and p.min() >= 0 and p.max() < 16,
            "decision shape or range")
    return y[np.arange(len(y))[:, None], p, np.arange(15)].reshape(-1, 9, 15).mean((1, 2))


def comparisons(a, b, runs, controls):
    require(runs["source"] == digest(__file__) and runs["model"] == digest(GRU)
            and controls["source"] == digest(E.__file__) and controls["protocol"] == digest(OUT/"load.md"),
            "changed controls")
    raw, ties = factors(b["success"])
    raw["recent"] = np.asarray(controls["results"]["both"]["metrics"]["recent"]["families"])
    for mode in MODES:
        z = runs["modes"][mode]
        screen = controls["results"][mode]
        for split, d in (("train", a), ("dev", b)):
            bins, x, cuts = encode(a, d, mode == "both")
            rb, rx, y = E.inputs(a, d, mode == "both")
            CHECK(bins, rb)
            CHECK(x, rx)
            CHECK(cuts, z["cuts"])
            require(hash_array(x) == z[split] and (split == "dev" or hash_array(y) == z["labels"]),
                    "GRU and controls disagree on inputs")
        s = {k: np.asarray(row["families"]) for k, row in screen["metrics"].items()}
        for k in (*E.factors(b["success"]), "recent"):
            same(raw[k], s[k])
        for k, row in screen["logs"].items():
            same(taken(y, row["decisions"]), s[k])
        A.intervals(screen["metrics"], s)
        gru = []
        for seed in A.F.SEEDS:
            r = z["fits"][str(seed)]
            require(r["seed"] == seed and r["epochs"] == 60 and r["writes"] == x.size
                    and r["action_tables"] == len(x), "GRU fit")
            rates = taken(y, r["decisions"])
            raw[f"{mode}_gru_{seed}"] = rates
            gru.append(rates)
        m = raw[mode+"_gru"] = np.mean(gru, axis=0)
        for k in ("full", "causal", "hindsight", "central", "belief", "privileged_pair", "ceiling"):
            raw[mode+"_"+k] = s[k]
            raw[mode+"_"+k+"_minus_gru"] = s[k]-m
        raw[mode+"_gru_minus_recent"] = m-s["recent"]
        raw[mode+"_gru_minus_best"] = m-s[screen["best"]]
    for k in ("gru", "full", "causal", "belief"):
        raw["side_effect_"+k] = raw["both_"+k]-raw["axial_"+k]
        if k != "gru":
            same(raw["side_effect_"+k], controls["side_effect"][k]["families"])
    summary = A.C.summarize(raw)
    return dict(metrics=summary, ties=ties, checked_intervals=A.intervals(summary, raw))


def render(result):
    m, physics = result["metrics"], result["physics"]
    def pp(k):
        v = m[k]
        return "{:.2f} [{:.2f}, {:.2f}]".format(*(100*p for p in (v["mean"], *v["ci"])))
    rows = ["# FetchSlide load intervention replay and recurrent control",
            "", "Development only. [Design](load.md) · [Receipts and paired scores](load_audit.json)",
            "", "## Independent replay", "",
            "| Split | Exact launches | Total table rows checked | Goal labels | Max COM residual (m) |",
            "|---|---:|---:|---:|---:|"]
    for split, d in physics.items():
        rows.append(f'| {split} | {d["launches"]} | {d["all_rows"]} | {d["success_terms"]} | '
                    f'{d["max_com_error_m"]:.2e} |')
    rows.extend(["", "Recreated each archived reset and visited its nine siblings in reverse. Fresh random "
                 "seeds chose one launch per sibling, excluding the original duplicate. All replay traces "
                 "matched exactly. Both before and after each launch the puck’s local center of mass matched "
                 "the predicted −8, 0 or +8 mm shift. The 2 kg mass, outer shape and inertia tensor passed "
                 "independent checks. All archived traces reproduced their success labels.",
                 "", "## What information can change the action?", "",
                 "| Extra information | Success gain (pp) | No common optimal launch (%) |",
                 "|---|---:|---:|"])
    for name, k in (("Insert given track", "mass"), ("Track given insert", "track"),
                    ("Both given only the reset", "joint")):
        rows.append(f'| {name} | {pp(k+"_gain")} | {pp(k+"_no_common")} |')
    rows.extend(["", "These are separate oracle comparisons. The gains need not add. All successful actions "
                 "tie and all launches tie for an unreachable goal. The comparisons group siblings with the "
                 "same reset and goal, holding the known factor fixed.",
                 "", "## Two-byte recurrent control", "",
                 "Each record includes four speed bits, three training-octile bits and either the lateral "
                 "sign or a zero bit. A quantized GRU stores two bytes after each of eight probes. Its "
                 "shared weights predict a 16 × 15 success table using training labels. The goal arrives "
                 "after the probes. The scores average three separately deployed fits (17, 29, 43), "
                 "each trained for 60 epochs and 840 updates. No learned frame selector was fitted.",
                 "", "| Development metric | Axial + sign | Axial only |", "|---|---:|---:|"])
    for name, k in (("Recent (%)", "recent"), ("Full (%)", "full"), ("Causal pair (%)", "causal"),
                    ("Belief (%)", "belief"), ("GRU (%)", "gru"), ("Causal pair − GRU (pp)", "causal_minus_gru"),
                    ("Full − GRU (pp)", "full_minus_gru")):
        left, right = (pp(k if k == "recent" else mode+"_"+k) for mode in MODES)
        rows.append(f"| {name} | {left} | {right} |")
    rows.extend(["", f'The paired effect of adding the sign to the GRU is {pp("side_effect_gru")} pp. '
                 "All intervals use 20,000 paired resamples of the 48 development families at seed 191223. "
                 "They describe variation across families, with training seeds held fixed.",
                 "", "## Reproduce", "", "From the repository root with the local environments installed,",
                 "", "```sh", "export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
                 "audit=scripts/aggregate_results/physical_fetch_load_audit.py",
                 '~/miniconda3/envs/pretrain/bin/python -B "$audit" --gru | '
                 '/private/tmp/cvwm-fetch-env/bin/python -B "$audit" --audit', "```",
                 "", "Existing receipts are compared in memory and left unchanged.", ""])
    return "\n".join(rows)


def audit():
    a, b = (bank(s) for s in SEEDS)
    physics = {s: replay(d, s) for s, d in (("train", a), ("dev", b))}
    runs, controls = json.load(sys.stdin), read("load_controls")
    scores = comparisons(a, b, runs, controls)
    result = dict(physics=physics, gru=runs, **scores, controls=digest(OUT/"load_controls.json"),
                  sources={Path(p).name: digest(p) for p in (__file__, A.__file__, E.__file__, A.C.__file__, GRU)})
    report = render(result)
    path = OUT/"load_audit.json"
    if path.exists():
        old = read("load_audit")
        for k in ("physics", "controls", "sources", "metrics", "ties"):
            require(old[k] == result[k], "changed "+k)
        for mode in MODES:
            for seed, run in runs["modes"][mode]["fits"].items():
                prev = old["gru"]["modes"][mode]["fits"][seed]
                for k in ("state", "decisions", "scores_sha256"):
                    require(run[k] == prev[k], "changed GRU "+k)
    else:
        with path.open("x") as handle:
            json.dump(result, handle, allow_nan=False)
    path = OUT/"load_audit.md"
    if path.exists():
        require(path.read_text() == report, "changed report")
    else:
        with path.open("x") as handle:
            handle.write(report)
    print(report)


if __name__ == "__main__":
    if sys.argv[1:] == ["--gru"]:
        json.dump(fit(), sys.stdout, allow_nan=False)
    elif sys.argv[1:] == ["--audit"]:
        audit()
    else:
        raise SystemExit("Pass --gru or --audit")
