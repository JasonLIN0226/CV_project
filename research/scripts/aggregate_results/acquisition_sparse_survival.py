"""Post-fit-only marker survival in saved greedy PushT development traces."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


RUNS = Path(__file__).resolve().parents[2] / "runs"
OUT = RUNS / "acquisition_sparse_20261214"
VERSIONS = ("v5b", "v5c")
SEEDS = {17:113, 29:127, 43:149}
PATHS = {"mixed16":16, "cold16":16, "mixed4":4, "cold4":4}
MAIN = tuple(PATHS)[:3]
FIRST, RECENT = 6, 4
LAGS = (0, 1, 2, 4, 8, 16, 24, 32)
BOOT = 65433
DRAWS = 20000
MARKER_HASH = "1d3a4f6ae21ad7492c996fc8535424c6fa2ba39a6877d4288049a2de0c9ff110"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path, checksums):
    content = path.read_bytes()
    checksums[str(path.relative_to(RUNS))] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def check_schedule(info, paths):
    cumulative = info["cumulative"]
    require(len(cumulative) == len(info["curve"]) == 30 and info["sampled_paths"] == paths
            and info["counts"] == cumulative[-1] and info["counts"]["updates"] == 1350
            and all(row["updates"] == 45*epoch and row["paths"] == 2880*epoch*paths
                    for epoch, row in enumerate(cumulative, 1)), "Incomplete optimizer schedule")


def completed(arms, checksums):
    """Read every requested fit receipt before touching any timing evidence."""
    require(arms and set(arms) <= set(PATHS) and len(set(arms)) == len(arms), "Unknown or repeated arm")
    files = {(v,a,s):OUT/v/f"{a}_{s}.json" for v in VERSIONS for a in arms for s in SEEDS}
    missing = [p.name+" ("+p.parent.name+")" for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Post-fit grid incomplete. Missing " + ", ".join(missing))
    packs = {}
    for (v,a,s), path in files.items():
        record = load(path, checksums)
        fit, dev = record["fit"], record["development"]
        meta, info = fit["signature"], fit["train"]
        require((meta["version"], meta["arm"], meta["seed"], meta["actor"]) == (v,a,s,SEEDS[s]),
                "Unexpected variant, arm or seed")
        require(meta["gpu"] == "cpu" if a == "cold4" else "H200" in meta["gpu"], "Unexpected device")
        check_schedule(info, PATHS[a])
        require(meta["train"]["split"] == "train"
                and meta["train"]["count"] == 2880 and meta["train"]["version"] == v
                and len(fit["checkpoint"]) == 64 and meta["basis"] == dev["basis_sha256"],
                "Missing or incomplete fit receipt")
        require(dev["split"] == "validation" and dev["version"] == v and dev["count"] == 96
                and dev["first"] == FIRST and record["scores"]["counts"]["updates"] == 0,
                "Expected post-fit development evaluation")
        packs[v,a,s] = record
    return packs


def reference(version, checksums):
    """Check IDs and family order, reproduce published development cue rates."""
    require(version in VERSIONS, "Unknown version")
    folder = RUNS / "matched_targets_20261210" / "pusht" / version
    source = folder / "validation_marker_frames.json"
    markers = load(source, checksums)
    require(checksums[str(source.relative_to(RUNS))] == MARKER_HASH, "Marker file changed")
    cross = RUNS / "acquisition_crossover_20261212"
    rates = load(cross/"summary.json", checksums)["data"][version]["results"]["cue"]["by_seed"]
    common = None
    checks = 0
    for index, seed in enumerate(SEEDS):
        original = load(folder/f"seed_{seed}"/"episodes.json", checksums)
        anchor = original["marker"]
        ids, families = anchor["id"], anchor["family_id"]
        require(len(ids) == len(markers) == 96 and set(ids) == set(markers)
                and Counter(families) == {f"cog_validation_{i:03d}":3 for i in range(32)}
                and all(i in (f+"_s0",f+"_s1",f+"_s2") for i,f in zip(ids, families)), "Development IDs")
        marks = [markers[i] for i in ids]
        require(original.get("marker_frames", markers) == markers
                and anchor["kept"] == [[r[0], r[-1]] for r in marks], "Archived marker endpoints")
        old = load(cross/version/f"crossover_{seed}.json", checksums)
        clocks = load(RUNS/"acquisition_clock_controls_20261213"/version/f"controls_{seed}.json", checksums)
        q = clocks["clocks"]
        require(clocks["split"] == "validation" and clocks["version"] == version and clocks["seed"] == seed
                and old["development"] == clocks["development"] and len(q) == 96
                and families == old["families"] == clocks["families"], "Development alignment")
        for f in set(families):
            group = [i for i,x in enumerate(families) if x == f]
            require(len({(q[i], tuple(marks[i])) for i in group}) == 1, "Unmatched sibling clocks")
        require(all(r == list(range(r[0], r[0]+3)) and r[0]+RECENT >= FIRST
                    and stop-r[-1]-RECENT >= max(LAGS) for r,stop in zip(marks,q)), "Marker support")
        require(set(old["scores"]) == set(rates) and len(rates) == 11, "Missing historical control")
        for arm, score in old["scores"].items():
            require(len(score["kept"]) == 96, "Previous kept count")
            hit = sum(bool(set(pair).intersection(r)) for pair,r in zip(score["kept"],marks))/96
            require(abs(hit-rates[arm][index]) < 1e-12, "Archived cue hit rate")
            checks += 1
        receipt = dict(ids=ids, families=families, q=q, markers=marks, development=old["development"])
        require(common is None or common == receipt, "Order changed across seeds")
        common = receipt
    return dict(**common, reproduced_rates=checks)


def event(trace, marks, stop, kept, age):
    """The first missing display after the last offer is an absorbing event."""
    m = np.asarray(marks)
    trace = np.asarray(trace)
    require(m.shape == (3,) and m.dtype.kind in "iu" and np.all(np.diff(m) == 1), "Display duration")
    offered = m + RECENT
    require(FIRST <= offered[0] and offered[-1] <= stop, "Ineligible marker clock")
    n = stop - FIRST + 1
    require(trace.ndim == 2 and trace.shape[1] == 2 and trace.dtype.kind in "iu" and len(trace) >= n
            and np.all(trace[n:] == -1), "Missing or incorrectly padded clock")
    memory = trace[:n]
    require(np.all(memory[:,0] < memory[:,1]), "Duplicate or unordered slots")
    previous = np.vstack(([0,1], memory[:-1]))
    candidate = np.column_stack((previous, np.arange(FIRST, stop+1)-RECENT))
    require((memory[:,:,None] == candidate[:,None,:]).any(2).all(), "Illegal retrieval or future write")
    require(np.array_equal(memory[-1], kept) and np.array_equal(stop-memory[-1], age), "Terminal alignment")
    present = (memory[:,:,None] == m[None,None,:]).any(1)
    admitted = present[offered-FIRST, np.arange(3)]
    hit = present[offered[-1]-FIRST:].any(1)
    require(bool(admitted.any()) == bool(hit[0]) and np.all(hit[1:] <= hit[:-1]),
            "Inconsistent display survival")
    loss = int(hit.sum()) if not hit[-1] else None
    individual = []
    for j, t in enumerate(offered):
        trail = present[t-FIRST:,j]
        require(np.all(trail[1:] <= trail[:-1]), "Recovered evicted frame")
        individual.append(int(trail.sum()) if not trail[-1] else None)
    return dict(last_offer=int(offered[-1]), stop=int(stop), follow_up=len(hit)-1,
                admitted=admitted.tolist(), frame_first_absent=individual, first_absent=loss,
                final_count=int(present[-1].sum()))


def events(record, ref, seed):
    scores = record["scores"]
    require(record["families"] == ref["families"] and scores["q"] == ref["q"]
            and record["development"] == ref["development"], "Sparse and archived development order")
    retained = np.asarray(scores["retained"])
    expected = sum(t-FIRST+1 for t in ref["q"])
    counts = scores["counts"]
    require(retained.shape == (96, max(ref["q"])-FIRST+1, 2)
            and len(scores["kept"]) == len(scores["age"]) == 96
            and counts["active_decisions"] == counts["reader_calls"] == counts["base_calls"] == expected
            and counts["paths"] == 96 and ref["development"]["queries"] == expected, "Incomplete greedy replay")
    rows = []
    for i, m in enumerate(ref["markers"]):
        info = event(retained[i], m, ref["q"][i], scores["kept"][i], scores["age"][i])
        rows.append(dict(seed=seed, episode=ref["ids"][i], family=ref["families"][i], **info))
    return rows


def ratio(a, b):
    return float(a/b) if b else None


def summary(rows, draws):
    """Cluster resampling preserves all siblings and paired seeds inside a family."""
    groups, ids = np.unique([r["family"] for r in rows], return_inverse=True)
    require(len(groups) == draws.shape[1], "Unmatched bootstrap units")
    follow = np.array([r["follow_up"] for r in rows])
    first = np.array([np.inf if r["first_absent"] is None else r["first_absent"] for r in rows])
    entered, final = first > 0, np.isinf(first)
    all_rows = np.ones(len(rows), bool)

    def proportion(mask, eligible=all_rows):
        num = np.bincount(ids, mask & eligible, minlength=len(groups))
        den = np.bincount(ids, eligible, minlength=len(groups))
        a, b = num[draws].sum(1), den[draws].sum(1)
        defined = b > 0
        q = np.quantile(a[defined]/b[defined], [.025,.975]).tolist() if defined.any() else None
        return dict(rate=ratio(num.sum(), den.sum()), numerator=int(num.sum()), denominator=int(den.sum()),
                    ci=q, valid_draws=int(defined.sum()))

    curve = []
    for lag in range(int(follow.max())+1):
        have = follow >= lag
        alive = have & (first > lag)
        curve.append(dict(lag=lag, observed=int(have.sum()), entered=int((have & entered).sum()),
                          available=int(alive.sum()), rate=ratio(alive.sum(), have.sum()),
                          given_admission=ratio(alive.sum(), (have & entered).sum()),
                          first_absent=int((first == lag).sum()),
                          right_censored=int(((follow == lag) & final).sum())))
    by_frame = []
    for j in range(3):
        admit = np.array([r["admitted"][j] for r in rows])
        end = np.array([r["frame_first_absent"][j] is None for r in rows])
        by_frame.append(dict(admitted=proportion(admit), final=proportion(end),
                             final_given_admission=proportion(end, admit)))
    return dict(rows=len(rows), families=len(groups), landmarks={str(k):proportion(first > k, follow >= k)
                for k in LAGS}, final=proportion(final), final_given_admission=proportion(final, entered),
                never_admitted=proportion(~entered), evicted_later=proportion(entered & ~final),
                final_both=proportion(np.array([r["final_count"] == 2 for r in rows])),
                frame=by_frame, lag_curve=curve, traces=rows)


def percent(value):
    return "—" if value is None else f"{100*value:.1f}"


def display(result):
    lines = ["# How long does the PushT selector keep the marker?", "",
             "Post-fit development diagnostic of greedy deployment. The marker has three consecutive frames. "
             "The selector can store a frame at clock t when it leaves the four-frame recent window at t = frame + 4. "
             "Availability means at least one marked frame remains in either historical slot after the deletion. "
             "It does not measure whether the reader uses that evidence or how often sampled training paths survived.", "",
             "## Availability by decisions since the last marker offer", "",
             "Percent of all traces. The last column conditions on admission. Brackets give a 95% family bootstrap interval for the final unconditional rate.", "",
             "| Data | Arm | " + " | ".join(f"+{k}" for k in LAGS) + " | Final | Final given admission |",
             "|---|---|" + "---:|"*(len(LAGS)+2)]
    for v, cells in result["results"].items():
        for name, row in cells.items():
            landmark = " | ".join(percent(row["landmarks"][str(k)]["rate"]) for k in LAGS)
            last = row["final"]
            ci = ", ".join(map(percent,last["ci"]))
            cond = percent(row["final_given_admission"]["rate"])
            lines.append(f"| {v} | {name} | {landmark} | {percent(last['rate'])} [{ci}] | {cond} |")
    lines.extend(["", "## Where the marker disappears", "",
                  "Each of the first three columns after the arm measures whether that specific frame entered memory when eligible. "
                  "The next three columns partition the traces. A surviving marker at the final query is right-censored. "
                  "The final column gives the percentage of all traces ending with two marked frames.", "",
                  "| Data | Arm | First | Middle | Last | Never admitted | Lost later | Survived | Both at final |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for v, cells in result["results"].items():
        for name, row in cells.items():
            vals = [x["admitted"] for x in row["frame"]]
            vals += [row[key] for key in ("never_admitted","evicted_later","final","final_both")]
            lines.append(f"| {v} | {name} | " + " | ".join(percent(x["rate"]) for x in vals) + " |")
    lines.extend(["", "## First irreversible absence", "",
                  "Counts out of 288 traces. Each trace contributes once. The last column contains traces still holding a marked "
                  "frame at the final query.", "",
                  "| Data | Arm | Lag 0 | 1–4 | 5–8 | 9–16 | 17–32 | After 32 | Right-censored |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for v, cells in result["results"].items():
        for name, row in cells.items():
            curve = row["lag_curve"]
            counts = [sum(z["first_absent"] for z in curve[a:b])
                      for a,b in ((0,1),(1,5),(5,9),(9,17),(17,33),(33,None))]
            counts.append(sum(z["right_censored"] for z in curve))
            require(sum(counts) == row["rows"], "Missing absorption outcome")
            lines.append(f"| {v} | {name} | " + " | ".join(map(str, counts)) + " |")
    lines.extend(["", "Lag 0 is immediately after the third offer. During consecutive offers, replacing an earlier marked frame "
                  "with another still leaves a marker. Once any frame enters, removing every marked frame by lag 0 would require "
                  "two deletions on a single turn. Absence at lag 0 therefore means none entered. A later first absence is irreversible. "
                  "The JSON gives first-absence and censoring counts at every lag, with denominators restricted to episodes reaching that lag.", "",
                  "Each row covers 32 development families, three siblings and three paired fits. Follow-up ranges from "
                  f"{result['min_follow_up']} to {result['max_follow_up']} decisions. All displayed lags include every trace. "
                  "Intervals resample whole families 20,000 times with seed 65433 and condition on the trained policies. "
                  "When no marker enters, conditional retention is undefined.", "",
                  "The post-fit check validates the full fit grid, query clocks, sibling timing, all original display endpoints, "
                  "66 earlier cue-hit rates and every irreversible slot transition. "
                  "The four-path cold-start arm, when included, used CPU training. The main arms used H200. "
                  "This is an exploratory analysis of already scored trajectories.", ""])
    return "\n".join(lines)


def analyze(arms):
    hashes = {}
    packs = completed(arms, hashes)
    anchors = {v:reference(v,hashes) for v in VERSIONS}
    require(all(anchors["v5b"][k] == anchors["v5c"][k] for k in ("ids","families","q","markers")),
            "Renderings have different timing or order")
    ref = anchors["v5b"]
    duration = [q-m[-1]-RECENT for q,m in zip(ref["q"],ref["markers"])]
    draws = np.random.default_rng(BOOT).integers(32, size=(DRAWS,32))
    results = {}
    for v in VERSIONS:
        results[v] = {}
        for arm in arms:
            obs = [r for seed in SEEDS for r in events(packs[v,arm,seed], anchors[v], seed)]
            results[v][arm] = summary(obs, draws)
    return dict(results=results, min_follow_up=min(duration), max_follow_up=max(duration),
                bootstrap_seed=BOOT, bootstrap_draws=DRAWS, marker_rates_reproduced=sum(
                    ref["reproduced_rates"] for ref in anchors.values()), source=hashes,
                analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                first_absent="Lag from last offer. Zero means never admitted. Null means right-censored.",
                frame_first_absent="Lag from each specific frame's offer with the same conventions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=PATHS, default=MAIN)
    chosen = tuple(parser.parse_args().arms)
    result = analyze(chosen)
    suffix = "" if chosen in (MAIN, tuple(PATHS)) else "_"+"_".join(chosen)
    stem = OUT / ("survival"+suffix)
    report = display(result)
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    stem.with_suffix(".md").write_text(report)
    print(report)
