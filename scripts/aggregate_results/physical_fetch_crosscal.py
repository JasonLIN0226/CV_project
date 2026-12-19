"""Cross-speed FetchSlide decision probes with one launch per station."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_filter as F
from scripts.aggregate_results import physical_fetch_stations as S

C = F.C
OUT = C.OUT
CALIBRATION = {"near": (8, 10), "wide": (4, 14)}
RELEASE = (7, 11)
GRU = C.F.ROOT/"scripts/evaluate/physical_fetch_gru.py"
BELIEF = Path(__file__).with_name("physical_fetch_filter_belief.py")


def compose(bank, study, train):
    probes = CALIBRATION[study]
    if set(probes) & set(RELEASE):
        raise ValueError("Calibration and decision launch IDs must be disjoint")
    n = len(bank["seed"])
    if n % 8:
        raise ValueError("Incomplete octet")
    groups = n//8
    rng = np.random.default_rng(5059 if train else 6049)
    family = np.arange(n).reshape(groups, 1, 8)
    siblings = np.concatenate([rng.random((groups, 6, 8)).argsort(1) for _ in range(4)], axis=1)
    x = C.F.bins(bank)[family, siblings][:, :, :, probes].reshape(-1, 16)
    y = bank["success"][family, siblings][:, :, :, RELEASE].reshape(-1, 16, 5)
    rng = np.random.default_rng(71089 if train else 72089)
    station = rng.random((groups*4, 8)).argsort(1)
    order = (2*station+rng.integers(0, 2, station.shape)).repeat(6, axis=0)
    stream = (16*order+np.take_along_axis(x, order, axis=1)).astype(np.uint8)
    return x, y, stream


class Independent:
    """Transfer from one of two calibration speeds to two other launch speeds."""

    def __init__(self, train, study):
        probe = C.F.bins(train).reshape(-1, 16)[:, CALIBRATION[study]]
        target = train["success"].reshape(-1, 16, 5)[:, RELEASE].astype(float)
        self.y = np.tile(target, (1, 8, 1)).reshape(len(target), 80)
        self.prior = target.mean(0)
        tags = np.arange(32, dtype=int)
        d = probe[:, tags//16].T-tags[:, None]%16
        z = np.exp(-1.3*d**2)
        self.lut = ((z/z.sum(1, keepdims=True)) @ target.reshape(len(target), 10)).reshape(32, 2, 5)
        self.freq = np.bincount((probe+16*np.arange(2)).ravel(), minlength=32)/probe.size
        self.calls = 0

    def predict(self, mem):
        if mem.dtype != np.uint8 or mem.ndim != 2:
            raise ValueError("Expected categorical observations")
        n = len(mem)
        sta = mem >> 5
        if np.any(np.diff(np.sort(sta, axis=1), axis=1) == 0):
            raise ValueError("Each fixture has exactly one probe")
        out = np.broadcast_to(self.prior, (n, 8, 2, 5)).copy()
        out[np.arange(n)[:, None], sta] = self.lut[mem & 31]
        self.calls += n
        return out.reshape(n, 16, 5)


def backups(model, steps, known):
    best = model.lut.max(1)
    end = np.maximum(np.maximum(best[:, None], best[None]), model.prior.max(0))
    values = [end if known else end.mean(2, keepdims=True)]
    for _ in range(steps):
        v = values[-1]
        keep = np.maximum(np.maximum(v[None, :, :], v[:, None, :]), v[:, :, None])
        values.append(np.einsum("ijkg,k->ijg", keep, model.freq))
    return values


def finite(model, x, known=False):
    """Optimize the independent finite prediction surrogate at each overflow."""
    if x.ndim != 2 or x.shape[1] < 3 or x.dtype != np.uint8:
        raise ValueError("Need at least one overflow")
    n, t = x.shape
    copies = 5 if known else 1
    values = backups(model, t-3, known)
    flat = x.repeat(copies, axis=0)
    mem = flat[:, :2]
    row = np.arange(len(mem))
    for j in range(2, t):
        pool = np.column_stack((mem, flat[:, j]))
        pairs = pool[:, [[1, 2], [0, 2], [0, 1]]]
        a, b = (pairs & 31).transpose(2, 0, 1)
        scores = values[t-1-j][a, b, (row % copies)[:, None]]
        mem = pairs[row, scores.argmax(1)]
    actions = model.predict(mem).argmax(1)
    if known:
        actions = actions[row, row % copies].reshape(n, copies)
    return actions, mem


def four_codes(model, x, seed):
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    start = perf_counter()
    with threadpool_limits(limits=1):
        encoder = KMeans(n_clusters=4, n_init=16, random_state=seed)
        encoder.fit(model.lut.reshape(32, -1), sample_weight=model.freq)
    code = encoder.labels_.astype(np.uint16)
    table = encoder.cluster_centers_.reshape(4, 2, 5)
    train_seconds = perf_counter()-start
    start = perf_counter()
    state = np.zeros(len(x), dtype=np.uint16)
    for token in x.T:
        shift = 2*(token >> 5).astype(np.uint16)
        state = (state & ~(np.uint16(3) << shift)) | (code[token & 31] << shift)
    if state.dtype != np.uint16 or state.nbytes != 2*len(x):
        raise ValueError("State overflow")
    idx = (state[:, None] >> (2*np.arange(8))) & 3
    p = table[idx].reshape(-1, 16, 5).argmax(1)
    return dict(decisions=p, state=state, seed=seed, bytes=2, writes=x.size, action_tables=len(x),
                code=code.tolist(), table=table.tolist(), shared_bytes=code.nbytes+table.nbytes,
                train_seconds=train_seconds, inference_seconds=perf_counter()-start)


def fixed_and_references(train, study, x, y):
    model = Independent(train, study)
    n, t = x.shape
    rules = C.simple(x)
    del rules["medium_fast"]
    rules["fastest"] = C.select_by((x.astype(int) >> 4) & 1)
    rules["central"] = C.select_by(-abs(50*(x.astype(int)%16)+25-360))
    gain = np.maximum(model.lut.max(1)-model.prior.max(0), 0.).mean(1)
    rules["single_gain"] = C.select_by(gain[x & 31])
    rules["recent"] = np.empty((n, 0), dtype=int)
    rules["full"] = np.broadcast_to(np.arange(t), x.shape)
    rows = {}
    for k, ids in rules.items():
        start = perf_counter()
        mem = np.take_along_axis(x, ids, axis=1)
        p = model.predict(mem).argmax(1)
        rows[k] = dict(decisions=p.tolist(), bytes=mem.shape[1], action_tables=n,
                       inference_seconds=perf_counter()-start)
    for k in ("coverage_goals", "one_step", "finite", "informed"):
        start, old = perf_counter(), model.calls
        if k == "coverage_goals":
            mem = S.cover(x)
            decisions = model.predict(mem).argmax(1)
        elif k == "one_step":
            decisions, mem = C.reference(model, x)
        else:
            decisions, mem = finite(model, x, k == "informed")
        rows[k] = dict(decisions=decisions.tolist(), mem=mem.tolist(), bytes=2,
                       action_tables=model.calls-old, inference_seconds=perf_counter()-start)
    fits = {f"codes_{seed}": four_codes(model, x, seed) for seed in F.SEEDS}
    idx = np.asarray(list(combinations(range(t), 2)))
    decisions = model.predict(x[:, idx].reshape(-1, 2)).argmax(1).reshape(n, len(idx), 5)
    ceiling = np.take_along_axis(y, decisions, axis=1).mean(2).max(1).reshape(-1, 24).mean(1)
    return rows, pack(fits, n), ceiling.tolist()


def pack(fits, n):
    for item in fits.values():
        if item["bytes"] != 2 or item["state"].nbytes != n*2 or item["writes"] != 8*n:
            raise ValueError("Incorrect state cost")
        if "scores" in item:
            np.testing.assert_array_equal(item.pop("scores").argmax(1), item["decisions"])
        item["state"] = item["state"].tolist()
        item["decisions"] = item["decisions"].tolist()
    return fits


def compact(method, x, y, probes, dev):
    if method == "gru":
        from scripts.evaluate import physical_fetch_gru as G
        fits = {f"gru_{s}": G.fit(probes, y, dev, seed=s) for s in F.SEEDS}
    else:
        from scripts.aggregate_results import physical_fetch_filter_belief as B
        fits = {"support": F.fit(x, y, dev)}
        for s in F.SEEDS:
            fits[f"belief_{s}"] = B.fit(x, y, dev, s)
            fits[f"prototype_{s}"] = F.fit(x, y, dev, "prototype", s)
    return pack(fits, len(dev))


def compare(probe, targets, results):
    fixed, compact_fits = results["fixed"]["methods"], results["fixed"]["codes"]
    fits = {**compact_fits, **results["filters"]["fits"], **results["gru"]["fits"]}
    raw = {}
    for k, r in {**fixed, **fits}.items():
        decisions = np.asarray(r["decisions"])
        if decisions.shape != (len(probe), 5) or decisions.min() < 0 or decisions.max() >= 16:
            raise ValueError("Invalid launch IDs")
        scores = targets[np.arange(len(probe))[:, None], decisions, np.arange(5)].reshape(-1, 24, 5)
        raw[k] = scores.mean((1, 2))
        np.testing.assert_allclose(raw[k], S.score(targets, decisions), atol=1e-12)
    if sorted(fits) != sorted(["support"]+[f"{m}_{s}" for m in ("gru", "belief", "prototype", "codes")
                                            for s in F.SEEDS]):
        raise ValueError("Missing compact fits")
    for name in ("gru", "belief", "prototype", "codes"):
        raw[name] = np.mean([raw[f"{name}_{s}"] for s in F.SEEDS], axis=0)
    y = targets.reshape(-1, 24, 16, 5)
    common = y.mean(1).max(1)
    ceiling = y.max(2).mean(1)
    ties = (y == y.max(2, keepdims=True)).all(1).any(1)
    np.testing.assert_array_equal(ties, np.isclose(common, ceiling))
    per_schedule = y.reshape(-1, 4, 6, 16, 5).mean(2).max(2)
    np.testing.assert_allclose(per_schedule, np.repeat(common[:, None], 4, axis=1))
    raw["best_common"] = common.mean(1)
    raw["state_ceiling"] = ceiling.mean(1)
    raw["no_shared_optimum"] = 1.-ties.mean(1)
    raw["pair_ceiling"] = np.array(results["fixed"]["pair_ceiling"])
    if (np.any(raw["pair_ceiling"] > raw["state_ceiling"]+1e-12)
            or any(np.any(raw[k] > raw["pair_ceiling"]+1e-12) for k in fixed
                   if k not in ("full", "recent", "informed"))):
        raise ValueError("Inconsistent pair ceiling")
    alternatives = set(fixed)-{"finite", "one_step", "informed", "full"}
    best = max(sorted(alternatives), key=lambda k:raw[k].mean())
    alternatives.update(("support", "prototype", "belief", "gru", "codes"))
    strongest = max(sorted(alternatives), key=lambda k:raw[k].mean())
    raw["state_gain"] = raw["state_ceiling"]-raw["best_common"]
    raw["history_gain"] = raw["full"]-raw["recent"]
    raw["full_minus_common"] = raw["full"]-raw["best_common"]
    raw["finite_gain"] = raw["finite"]-raw["recent"]
    raw["recovery_gap"] = raw["finite_gain"]-.7*raw["history_gain"]
    raw["finite_minus_one_step"] = raw["finite"]-raw["one_step"]
    raw["finite_minus_fixed"] = raw["finite"]-raw[best]
    for k in ("finite", "one_step", "pair_ceiling", "state_ceiling"):
        raw[k+"_minus_strongest"] = raw[k]-raw[strongest]
    for k in alternatives:
        raw["finite_minus_"+k] = raw["finite"]-raw[k]
    for k in (*alternatives, "finite", "full", "one_step", "informed"):
        raw["regret_"+k] = raw["state_ceiling"]-raw[k]
    criteria = dict(state=raw["state_gain"].mean() >= .15, history=raw["history_gain"].mean() >= .15,
                    recovery=raw["recovery_gap"].mean() >= -1e-12,
                    gap=raw["finite_minus_strongest"].mean() >= .1-1e-12)
    return dict(controls=sorted(alternatives), best_fixed=best, strongest=strongest,
                criteria={k:bool(v) for k,v in criteria.items()},
                paired=C.summarize(raw), family_count=len(common), shots_per_profile=8,
                target_count=5, bootstrap_seed=191223, draws=20000, fit_seeds=F.SEEDS)


def provenance():
    files = [Path(__file__), Path(C.F.__file__), Path(C.__file__), Path(S.__file__), Path(F.__file__),
             BELIEF, GRU, OUT/"crosscal.md"]
    return {f.name:C.F.sha(f) for f in files}


def execute(study, phase):
    start = perf_counter()
    output = OUT/f"crosscal_{study}_{phase}.json"
    if output.exists():
        raise FileExistsError(output)
    sources = provenance()
    train, a = F._archive("patches", "train")
    dev, b = F._archive("patches", "dev")
    if np.intersect1d(train["seed"], dev["seed"]).size:
        raise ValueError("Family overlap")
    x, y, probes = compose(train, study, True)
    _, targets, stream = compose(dev, study, False)
    tags = dict(study=study, probe_ids=CALIBRATION[study], release_ids=RELEASE, inputs=[a, b], sources=sources)
    if phase == "fixed":
        methods, codes, ceiling = fixed_and_references(train, study, stream, targets)
        result = dict(methods=methods, codes=codes, pair_ceiling=ceiling)
        for k in ("recent", "full", "finite", "one_step"):
            print(study, k, S.score(targets, np.asarray(methods[k]["decisions"])).mean())
    elif phase == "report":
        records, hashes = {}, {}
        for k in ("fixed", "filters", "gru"):
            p = OUT/f"crosscal_{study}_{k}.json"
            record = json.loads(p.read_text())
            if record["tags"] != json.loads(json.dumps(tags)):
                raise ValueError("Changed source, method or protocol")
            records[k], hashes[k] = record["result"], C.F.sha(p)
        result = compare(stream, targets, records)
        result["hashes"] = hashes
        print(study, result["criteria"], result["strongest"])
        for k in ("state_gain", "history_gain", "finite_gain", "finite_minus_strongest",
                  "one_step_minus_strongest", "pair_ceiling_minus_strongest"):
            m = result["paired"][k]
            print(study, k, np.round(np.array([m["mean"], *m["ci"]])*100, 3))
    else:
        result = dict(fits=compact(phase, x, y, probes, stream))
    if sources != provenance():
        raise ValueError("Sources changed during scoring")
    payload = dict(tags=tags, result=result, elapsed=perf_counter()-start, numpy=np.__version__)
    text = json.dumps(payload, allow_nan=False)+"\n"
    with output.open("x") as handle:
        handle.write(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fixed", "filters", "gru", "report"))
    args = parser.parse_args()
    for setting in CALIBRATION:
        execute(setting, args.phase)
