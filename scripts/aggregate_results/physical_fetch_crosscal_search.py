"""Select one exploratory calibration menu using only cross-fitted training profiles."""
import argparse
from contextlib import contextmanager
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_crosscal as P


C, OUT = P.C, P.OUT
LOCK = OUT/"crosscal_search_train.json"
MENU = tuple((i, j) for i, j in combinations(range(4, 15), 2) if 3 <= j-i <= 6)


def candidates():
    return [(a, b) for a in MENU for b in MENU if set(a).isdisjoint(b)]


@contextmanager
def setting(calibration, release):
    if set(calibration) & set(release):
        raise ValueError("Launch speeds overlap")
    old = P.CALIBRATION, P.RELEASE
    try:
        P.CALIBRATION = {"sensitivity": tuple(calibration)}
        P.RELEASE = tuple(release)
        yield
    finally:
        P.CALIBRATION, P.RELEASE = old


def fold(train, k, samples=1024):
    if not 0 <= k < 3 or len(train["seed"]) != 96:
        raise ValueError("Expected one of three training folds")
    mask = np.arange(96)//32 == k
    fitted = {name: v[~mask] for name, v in train.items()}
    rng = np.random.default_rng(38900+k)
    families = rng.random((samples, 32)).argsort(1)[:, :8]+32*k
    siblings = rng.integers(0, 6, size=families.shape)
    bit = rng.integers(0, 2, size=families.shape)
    order = rng.random(families.shape).argsort(1)
    if np.intersect1d(train["seed"][families], fitted["seed"]).size:
        raise ValueError("Fold leakage")
    return fitted, (C.F.bins(train)[families, siblings], train["success"][families, siblings], bit, order)


def sample(panel, probe, release):
    bins, outcomes, choice, order = panel
    tags = 2*np.arange(8)+choice
    observed = np.take_along_axis(bins, np.asarray(probe)[choice][:, :, None], axis=2)[:, :, 0]
    x = np.take_along_axis(16*tags+observed, order, axis=1).astype(np.uint8)
    y = outcomes[:, :, release].reshape(-1, 16, 5)
    return x, y


def lookup(model, x):
    """One four-bit launch address at each of four fixed potential goals."""
    subset = np.array([0, 1, 3, 4])
    shifts = 4*np.arange(4, dtype=np.uint16)
    prior = model.prior.argmax(0)
    p = prior[subset].astype(np.uint16)
    state = np.full(len(x), (p << shifts).sum(), dtype=np.uint16)
    for token in x.T:
        scores = model.lut[token & 31][:, :, subset]
        best = scores.argmax(1)+(token[:, None] >> 5)*2
        before = (state[:, None] >> shifts) & 15
        update = np.where(scores.max(1) >= .7, best, before).astype(np.uint16)
        state = (update << shifts).sum(1, dtype=np.uint16)
    actions = np.broadcast_to(prior, (len(x), 5)).copy()
    actions[:, subset] = (state[:, None] >> shifts) & 15
    return actions, state


def score(y, choices):
    return float(y[np.arange(len(y))[:, None], choices, np.arange(5)].mean())


def screen(train, panel, probe, release):
    x, y = sample(panel, probe, release)
    with setting(probe, release):
        model = P.Independent(train, "sensitivity")
    methods = C.simple(x)
    del methods["medium_fast"]
    methods["fastest"] = C.select_by((x.astype(int) >> 4) & 1)
    methods["central"] = C.select_by(-abs(50*(x.astype(int)%16)+25-360))
    gain = np.maximum(model.lut.max(1)-model.prior.max(0), 0.).mean(1)
    methods["single_gain"] = C.select_by(gain[x & 31])
    rates = {}
    for k, idx in methods.items():
        mem = np.take_along_axis(x, idx, axis=1)
        rates[k] = score(y, model.predict(mem).argmax(1))
    rates["recent"] = score(y, model.predict(x[:, :0]).argmax(1))
    rates["coverage_goals"] = score(y, model.predict(P.S.cover(x)).argmax(1))
    rates["codes"] = score(y, P.four_codes(model, x, 17)["decisions"])
    rates["lookup"] = score(y, lookup(model, x)[0])
    best = max(sorted(rates), key=rates.get)
    full = score(y, model.predict(x).argmax(1))
    finite = score(y, P.finite(model, x)[0])
    top = float(y.max(1).mean())
    d = full-rates["recent"]
    return dict(baselines=rates, best=best, full=full, finite=finite, ceiling=top,
                history_gain=d, prior_to_ceiling=top-rates["recent"],
                recovery_gap=finite-rates["recent"]-.70*d,
                gap=finite-rates[best], full_gap=full-rates[best], selection_cost=full-finite)


def summarize(probe, release, records):
    eligible = all(row["history_gain"] >= .15-1e-12 and row["prior_to_ceiling"] >= .15-1e-12
                   and row["recovery_gap"] >= -1e-12 for row in records)
    return dict(calibration=probe, delivery=release, folds=records, eligible=eligible,
                worst=min(v["gap"] for v in records), mean=float(np.mean([v["gap"] for v in records])))


def choose(rows):
    eligible = [v for v in rows if v["eligible"]]
    return min(eligible, key=lambda r:(-r["worst"], -r["mean"], r["calibration"], r["delivery"]),
               default=None)


def signatures():
    return {**P.provenance(), "crosscal_search.md":C.F.sha(OUT/"crosscal_search.md"),
            Path(__file__).name:C.F.sha(__file__), "crosscal":C.F.sha(P.__file__)}


def search():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    start = perf_counter()
    sources = signatures()
    train, meta = P.F._archive("patches", "train")
    parts = [fold(train, k) for k in range(3)]
    rows = []
    for i, (probe, release) in enumerate(candidates(), 1):
        records = [screen(a, b, probe, release) for a, b in parts]
        rows.append(summarize(probe, release, records))
        if i%100 == 0:
            print(i, round(perf_counter()-start, 2), flush=True)
    selected = choose(rows)
    if signatures() != sources:
        raise ValueError("Study sources changed during search")
    result = dict(sources=sources, split=meta, seeds=[38900, 38901, 38902], combinations=1024,
                  candidates=rows, selected=selected, seconds=perf_counter()-start,
                  eligible=sum(v["eligible"] for v in rows), total=len(rows),
                  clear=sum(v["eligible"] and v["worst"] >= .1-1e-12 for v in rows))
    payload = json.dumps(result, allow_nan=False)+"\n"
    with LOCK.open("x") as f:
        f.write(payload)
    print("training candidates", len(rows), "eligible", result["eligible"], "clear", result["clear"])
    print("selected", selected)


def run(phase):
    if phase not in ("fixed", "filters", "gru", "report"):
        raise ValueError("Unrecognized evaluation")
    start = perf_counter()
    locked = json.loads(LOCK.read_text())
    output = OUT/f"crosscal_search_{phase}.json"
    if output.exists():
        raise FileExistsError(output)
    frozen = signatures()
    rows, selected = locked["candidates"], locked["selected"]
    if (locked["sources"] != frozen or locked["split"]["split"] != "train"
            or [(tuple(v["calibration"]), tuple(v["delivery"])) for v in rows] != candidates()
            or selected is None or selected != choose(rows)):
        raise ValueError("Unverified training selection")
    probe, release = selected["calibration"], selected["delivery"]
    train, a = P.F._archive("patches", "train")
    dev, b = P.F._archive("patches", "dev")
    if a != locked["split"] or np.intersect1d(train["seed"], dev["seed"]).size:
        raise ValueError("Family mismatch")
    tags = dict(sources=frozen, lock=C.F.sha(LOCK), calibration=probe, delivery=release,
                inputs=[a, b])
    with setting(probe, release):
        bins, y, probes = P.compose(train, "sensitivity", True)
        _, goals, x = P.compose(dev, "sensitivity", False)
        if phase == "fixed":
            methods, codes, ceiling = P.fixed_and_references(train, "sensitivity", x, goals)
            model = P.Independent(train, "sensitivity")
            tic = perf_counter()
            pred, state = lookup(model, x)
            methods["lookup"] = dict(decisions=pred.tolist(), state=state.tolist(), bytes=2,
                                     inference_seconds=perf_counter()-tic, action_tables=len(x))
            result = dict(methods=methods, codes=codes, pair_ceiling=ceiling)
        elif phase == "report":
            records, hashes = {}, {}
            for key in ("fixed", "filters", "gru"):
                file = OUT/f"crosscal_search_{key}.json"
                entry = json.loads(file.read_text())
                if entry["tags"] != tags:
                    raise ValueError("Input mismatch")
                records[key], hashes[key] = entry["result"], C.F.sha(file)
            standalone = records["fixed"]["methods"].pop("lookup")
            result = P.compare(x, goals, records)
            lookup_scores = P.S.score(goals, np.asarray(standalone["decisions"]))
            raw = {k:np.asarray(v["families"]) for k,v in result["paired"].items()}
            raw["lookup"] = lookup_scores
            raw["regret_lookup"] = raw["state_ceiling"]-lookup_scores
            raw["finite_minus_lookup"] = raw["finite"]-lookup_scores
            result["controls"] = sorted(result["controls"]+["lookup"])
            best = max(sorted((result["best_fixed"], "lookup")), key=lambda k:raw[k].mean())
            strongest = max(result["controls"], key=lambda k:raw[k].mean())
            result["best_fixed"], result["strongest"] = best, strongest
            raw["finite_minus_fixed"] = raw["finite"]-raw[best]
            for k in ("finite", "one_step", "pair_ceiling", "state_ceiling"):
                raw[k+"_minus_strongest"] = raw[k]-raw[strongest]
            result["criteria"]["gap"] = bool(raw["finite_minus_strongest"].mean() >= .1-1e-12)
            result["paired"] = C.summarize(raw)
            result["hashes"] = hashes
            print("selected", probe, release, "strongest", strongest, result["criteria"])
            for k in ("history_gain", "finite_gain", "finite_minus_strongest", "pair_ceiling_minus_strongest"):
                m = result["paired"][k]
                print(k, np.round(np.array([m["mean"], *m["ci"]])*100, 3))
        else:
            result = dict(fits=P.compact(phase, bins, y, probes, x))
    if signatures() != frozen or C.F.sha(LOCK) != tags["lock"]:
        raise ValueError("Source or training lock changed")
    payload = dict(tags=tags, result=result, elapsed=perf_counter()-start, numpy=np.__version__)
    with output.open("x") as f:
        f.write(json.dumps(payload, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "fixed", "filters", "gru", "report"))
    args = parser.parse_args()
    if args.phase == "train":
        search()
    else:
        run(args.phase)
