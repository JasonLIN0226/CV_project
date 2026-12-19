"""Training and paired replay of compact controls on composed FetchSlide development fixtures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_filter as F
from scripts.aggregate_results import physical_fetch_filter_belief as B
from scripts.aggregate_results import physical_fetch_offset as O

T, S, C = O.T, O.S, O.C
ROOT, OUT = C.F.ROOT, C.OUT
PANEL = ("stations_2", "stations_4", "stations_8", "double_8", "offset_8", "offset_12", "offset_16")
SEEDS = F.SEEDS
METHODS = ("support", "prototype", "belief", "gru")
GRU = ROOT/"scripts/evaluate/physical_fetch_gru.py"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def native(path):
    return json.loads(path.read_text())


def save(path, obj):
    payload = json.dumps(obj, allow_nan=False)+"\n"
    with path.open("x") as stream:
        stream.write(payload)


def meta():
    src = [Path(m.__file__) for m in (C, C.F, S, T, O, F, B)]
    src += [GRU, Path(__file__), OUT/"compact_protocol.md"]
    src += [OUT/(k+".md") for k in ("stations", "tandem", "offset_followup", "controls", "filter", "filter_belief")]
    return {p.resolve().relative_to(ROOT).as_posix(): C.F.sha(p) for p in src}


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def banks():
    data, inputs = {}, {}
    for split in ("train", "dev"):
        part, receipt = F._archive("patches", split)
        with np.load(C.F.WORK/f"patches_{split}.npz", allow_pickle=False) as f:
            part["violation"] = f["violation"]
        require(part["violation"].shape == part["dx"].shape and
                part["violation"].dtype == bool, "violation mask")
        inputs[split] = receipt
        data[split] = {k: part[k] for k in ("seed", "success", "dx", "violation")}
    require(not np.intersect1d(data["train"]["seed"], data["dev"]["seed"]).size, "overlapping families")
    return data, inputs


def compose(bank, name, training):
    require(name in PANEL, "unexpected panel")
    task, k = name.split("_")
    if task == "stations":
        x, y, bins = S.compose(bank, int(k), training)
        m, t = int(k), 8
    elif task == "double":
        x, y, bins = T.data(bank, training, "double")
        m, t = 2, 8
    else:
        x, y, bins = O.data(bank, training, int(k))
        m, t = 2, int(k)
    n = len(bank["seed"])//m * 24
    require(x.shape == (n, t) and x.dtype == np.uint8 and y.shape == (n, 16, 5) and
            y.dtype == bool and bins.shape == (n, 16), "trial panel shape")
    require(np.all(np.diff(np.sort(x.astype(int)//16, axis=1), axis=1) > 0), "repeated calibration")
    np.testing.assert_array_equal(x%16, np.take_along_axis(bins, x//16, axis=1))
    return x, y, bins


def streams(data, name):
    train, y, bins = compose(data["train"], name, True)
    dev, actual, _ = compose(data["dev"], name, False)
    tags = dict(train_stream=array_sha(train), train_success=array_sha(y), bins=array_sha(bins),
                dev_stream=array_sha(dev), train_profiles=len(y), dev_profiles=len(dev), records=dev.shape[1])
    return train, y, bins, dev, actual, tags


def pack(report, n, t):
    require(report["bytes"] == 2 and report["writes"] == n*t and report["action_tables"] == n,
            "inference budget")
    state, decisions, scores = (report[k] for k in ("state", "decisions", "scores"))
    require(state.nbytes == 2*n and ((state.shape == (n,) and state.dtype == np.uint16)
            or (state.shape == (n, 2) and state.dtype == np.uint8)), "persistent state")
    require(scores.shape == (n, 16, 5) and np.isfinite(scores).all(), "predictive table")
    np.testing.assert_array_equal(decisions, scores.argmax(1))
    result = {k:v for k,v in report.items() if k not in ("state","scores","decisions")}
    return dict(**result, decisions=decisions.tolist(), state=state.tolist(),
                scores_sha=array_sha(scores), state_sha=array_sha(state))


def fit(method, train, y, bins, dev):
    versions = {"numpy":np.__version__}
    fits = {}
    if method == "gru":
        from scripts.evaluate import physical_fetch_gru as G
        versions["torch"] = str(G.torch.__version__)
        for seed in SEEDS:
            run = G.fit(train, y, dev, seed=seed)
            run["shared_array_bytes"] = 4*run["parameter_count"]
            fits[f"gru_{seed}"] = pack(run, *dev.shape)
    elif method == "filters":
        import sklearn
        versions["sklearn"] = sklearn.__version__
        fits["support"] = pack(F.fit(bins, y, dev), *dev.shape)
        for seed in SEEDS:
            fits[f"prototype_{seed}"] = pack(F.fit(bins, y, dev, "prototype", seed), *dev.shape)
    elif method == "belief":
        for seed in SEEDS:
            fits[f"belief_{seed}"] = pack(B.fit(bins, y, dev, seed), *dev.shape)
    else:
        raise ValueError(method)
    return fits, versions


def execute(method):
    data, inputs = banks()
    source = meta()
    for name in PANEL:
        if method == "gru" and name.startswith("stations"):
            continue
        output = OUT/f"compact_{method}_{name}.json"
        train, y, bins, dev, _, tags = streams(data, name)
        if output.exists():
            old = native(output)
            require((old["source"],old["panel"],old["method"],old["streams"],old["inputs"]) ==
                    (source,name,method,tags,inputs), "unexpected existing receipt")
            continue
        start = perf_counter()
        reports, versions = fit(method, train, y, bins, dev)
        seconds = perf_counter()-start
        require(meta() == source, "source changed during run")
        save(output, dict(source=source, inputs=inputs, panel=name, streams=tags, versions=versions,
                          method=method, fits=reports, seconds=seconds))
        print(method, name, len(reports), round(seconds, 2), flush=True)


def rate(y, actions):
    a = np.asarray(actions)
    require(a.shape == (len(y),5) and a.dtype.kind in "iu" and a.min() >= 0 and a.max() < 16, "invalid launch IDs")
    direct = y[np.arange(len(y))[:,None], a, np.arange(5)].reshape(-1, 24, 5).mean((1,2))
    np.testing.assert_array_equal(S.score(y,a), direct)
    return direct


def checked(entry, key, values):
    np.testing.assert_allclose(entry["metrics"][key]["families"], values, atol=1e-12, rtol=0)
    np.testing.assert_allclose(entry["metrics"][key]["mean"], np.mean(values), atol=1e-12, rtol=0)


def load_arms(name, y, tags, source, inputs):
    hashes, fits, raw = {}, {}, {}
    methods = ["filters","belief","gru"]
    for method in methods:
        prior = method=="gru" and name.startswith("stations")
        file = OUT/("stations_gru.json" if prior else f"compact_{method}_{name}.json")
        data = native(file)
        hashes[file.name] = C.F.sha(file)
        if prior:
            require(data["gru"] == C.F.sha(GRU) and
                    data["code"] == C.F.sha(Path(__file__).with_name("physical_fetch_station_gru.py")), "GRU code")
            station = data["records"][name.split("_")[1]]
            for seed in SEEDS:
                item = station["results"][str(seed)]
                item["decisions"] = item.pop("decision")
                item["shared_array_bytes"] = 4*item["parameter_count"]
                checked(station, str(seed), rate(y, item["decisions"]))
                fits[f"gru_{seed}"] = item
        else:
            require((data["source"],data["panel"],data["method"],data["streams"],data["inputs"]) ==
                    (source,name,method,tags,inputs), "receipt provenance")
            fits.update(data["fits"])
    expected = {"support"} | {f"{m}_{s}" for m in METHODS[1:] for s in SEEDS}
    require(set(fits) == expected, "missing fits")
    for key, r in fits.items():
        state = np.asarray(r["state"])
        require(r["bytes"] == 2 and r["writes"] == len(y)*tags["records"] and
                r["action_tables"] == len(y) and state.min() >= 0 and state.dtype.kind in "iu", "matched bytes")
        if key.startswith("gru"):
            require(state.shape == (len(y), 2) and state.max() <= 255 and r["epochs"] == 60 and
                    r["updates"] == 60*((tags["train_profiles"]+63)//64), "GRU state and updates")
        else:
            require(state.shape == (len(y),) and state.max() < r["states"] <= 65536, "dictionary")
        if key != "support":
            require(r["seed"] == int(key.split("_")[1]), "mismatched seed")
        raw[key] = rate(y, r["decisions"])
    for m in METHODS[1:]:
        raw[m] = np.mean([raw[f"{m}_{s}"] for s in SEEDS], axis=0)
    if name.startswith("stations"):
        checked(station, "mean", raw["gru"])
    costs = {k:{field:v for field,v in row.items() if field not in ("decisions","state")} for k,row in fits.items()}
    return raw, hashes, costs


def controls(name):
    task, k = name.split("_")
    if task == "stations":
        filename, keys, src = "stations", [k], S
    elif task == "double":
        filename, keys, src = "tandem", ["double"], T
    else:
        filename, keys, src = "offset_followup", ["original_"+k, "conditional_"+k], O
    file = OUT/(filename+".json")
    doc = native(file)
    require(doc.get("code", doc.get("source")) == C.F.sha(src.__file__) and
            doc["protocol"] == C.F.sha(OUT/(filename+".md")), "changed controls")
    return {k:doc["results"][k] for k in keys}, {file.name:C.F.sha(file)}


def compare(base, entry, y):
    actions = entry.get("actions", entry.get("decisions"))
    rates = {k:rate(y,v) for k,v in actions.items()}
    for k,v in rates.items():
        checked(entry,k,v)
    joint = y.reshape(-1,24,16,5)
    rates["ceiling"] = joint.max(2).mean((1,2))
    rates["best_common"] = joint.mean(1).max(1).mean(1)
    for k in ("ceiling","best_common"):
        if k in entry["metrics"]:
            checked(entry,k,rates[k])
    rates["privileged_pair"] = np.asarray(entry["metrics"]["privileged_pair"]["families"])
    require(np.all(rates["privileged_pair"] <= rates["ceiling"]+1e-12)
            and np.all(rates["causal"] <= rates["privileged_pair"]+1e-12), "bound violation")
    eligible = set(actions)-{"full","causal","hindsight"}
    best = max(sorted(eligible),key=lambda k:rates[k].mean())
    require(best == entry["best"], "archived strongest fixed rule")
    rates.update(base)
    strongest = max(sorted(eligible | set(METHODS)), key=lambda k:rates[k].mean())
    rates["archived_best"] = rates[best]
    rates["strongest"] = rates[strongest]
    rates["history_gain"] = rates["full"]-rates["recent"]
    rates["causal_gain"] = rates["causal"]-rates["recent"]
    rates["recovery_gap"] = rates["causal_gain"]-.7*rates["history_gain"]
    for alt in METHODS+("strongest",):
        for ref in ("causal", "privileged_pair", "ceiling", "full", "recent", "archived_best"):
            rates[ref+"_minus_"+alt] = rates[ref]-rates[alt]
    require(np.all(rates["ceiling_minus_strongest"] >= -1e-12), "above factual ceiling")
    result = C.summarize(rates)
    return dict(best_fixed=best, strongest=strongest, metrics=result,
                causal_margin_met=bool(rates["causal_minus_strongest"].mean() >= .10-1e-12),
                pair_bound_excludes=bool(rates["privileged_pair_minus_strongest"].mean() < .10-1e-12))


def report():
    data, inputs = banks()
    source = meta()
    summary = {}
    for name in PANEL:
        _, _, _, _, y, tags = streams(data,name)
        raw, hashes, costs = load_arms(name, y, tags, source, inputs)
        prior, refs = controls(name)
        scores = {k:compare(raw,v,y) for k,v in prior.items()}
        summary[name] = dict(groups=len(y)//24, streams=tags, receipts={**hashes,**refs}, costs=costs, results=scores)
        for k, comp in scores.items():
            keys = ("recent","full","causal","archived_best",*METHODS,"privileged_pair","causal_minus_strongest")
            print(name,k,comp["strongest"],[round(100*comp["metrics"][p]["mean"],2) for p in keys])
    payload = dict(source=source, inputs=inputs, results=summary, seed=191223, draws=20000,
                   fit_seeds=SEEDS, compounds=24, goals=5)
    file = OUT/"compact_summary.json"
    if file.exists():
        require(native(file) == json.loads(json.dumps(payload)), "changed paired scores")
    else:
        save(file,payload)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("filters","gru","belief","report"))
    phase=parser.parse_args().phase
    if phase == "report":
        report()
    else:
        execute(phase)
