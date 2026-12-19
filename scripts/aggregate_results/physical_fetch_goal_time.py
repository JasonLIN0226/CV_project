"""E4 goal availability at fixed action, sensor, history and record budget."""
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_capacity as K

E = K.E
OUT = K.OUT
TIMES = (8, 4, 0)
POLICIES = ('projection', 'secondary', 'command', 'singleton')


def select(model, mem, token, goals, method, rank):
    pool = np.column_stack([mem, token])
    k = mem.shape[1]
    rows = np.arange(len(mem))
    if method in ('command', 'singleton'):
        values = rank[method][pool]
        scores = values.mean(2) if goals is None else values[rows, :, goals]
        idx = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(pool, idx, 1)
    drops = np.array([np.delete(np.arange(k+1), j) for j in range(k+1)])
    subsets = pool[:, drops]
    pred = model.predict(subsets.reshape(-1, k)).argmax(1).reshape(len(mem), k+1, -1)
    value = np.take_along_axis(model.predict(pool), pred, axis=1)
    if goals is None:
        scores = value.mean(2)
    else:
        scores = value[rows, :, goals]
        if method == "secondary":
            scores = np.where(scores == scores.max(1, keepdims=True), value.mean(2), -np.inf)
    return subsets[rows, scores.argmax(1)]


def deploy(model, x, k, when, method, rank, g=15):
    assert method in POLICIES and 0 <= when <= x.shape[1]
    known = np.tile(np.arange(g), len(x))
    mem = x[:, :k].copy()
    shared = mem.copy()
    for t in range(k, x.shape[1]):
        if t == max(k, when):
            shared = mem.copy()
            mem = mem.repeat(g, axis=0)
        new = x[:, t]
        if t >= when:
            new = new.repeat(g)
        mem = select(model, mem, new, known if t >= when else None, method, rank)
        assert mem.dtype == np.uint8 and mem.shape == (len(new), k)
    if when == x.shape[1]:
        shared = mem.copy()
        choice = model.predict(mem).argmax(1)
        mem = mem.repeat(g, axis=0)
    else:
        pred = model.predict(mem).argmax(1)
        choice = pred[np.arange(len(pred)), known].reshape(len(x), g)
    mem = mem.reshape(len(x), g, k)
    assert (mem[:, :, :, None] == x[:, None, None, :]).any(3).all()
    assert (np.diff(np.sort(mem, 2), axis=2) > 0).all()
    return choice, mem, shared


def bound(model, x, y, k):
    values = []
    for j in range(k+1):
        subsets = np.asarray(list(combinations(range(x.shape[1]), j)), dtype=int)
        m = x[:, subsets].reshape(len(x)*len(subsets), j)
        act = model.predict(m).argmax(1).reshape(len(x), -1, y.shape[-1])
        values.append(np.take_along_axis(y, act, axis=1))
    v = np.concatenate(values, axis=1)
    return v.mean(2).max(1), v.max(1).mean(1)


def score(y, act):
    return np.take_along_axis(y, act[:, None, :], axis=1)[:, 0].mean(1)


def run():
    train, dev = (E.L.data(split) for split in ("train", "dev"))
    assert not np.intersect1d(train["seed"], dev["seed"]).size
    bins, _, train_y = E.L.inputs(train, train, True)
    x, y = E.samples(train, dev, True, 8)
    model = E.Local(bins, train_y)
    rank = dict(command=model.observed, singleton=model.predict(np.arange(256, dtype=np.uint8)[:, None]).max(1))
    archive = K.read("capacity")
    assert archive["tokens"] == K.hash_array(x) and archive["outcomes"] == K.hash_array(y)
    results = {}
    for k in (1, 2):
        old = archive["results"][str(k)]
        static = {}
        for method in (*K.CONTROLS, "recent", "full"):
            saved = old["logs"][method]
            mem = np.asarray(saved["memory"], dtype=np.uint8)
            actions = model.predict(mem).argmax(1)
            K.CHECK(actions, saved["choices"])
            static[method] = K.paired(score(y, actions))
            K.same(static[method], old["metrics"][method]["families"])
        late, early = bound(model, x, y, k)
        K.same(K.paired(late), old["metrics"]["up_to_k"]["families"])
        results[k] = {}
        for when in TIMES:
            raw, logs = static.copy(), {}
            cap = late if when == 8 else early
            raw["ceiling"] = K.paired(cap)
            for method in POLICIES:
                start = perf_counter()
                act, mem, shared = deploy(model, x, k, when, method, rank)
                elapsed = perf_counter()-start
                success = score(y, act)
                assert (success <= cap + 1e-12).all()
                if when == 8 and method in ("projection", "secondary"):
                    K.CHECK(act, old["logs"]["project"]["choices"])
                    K.CHECK(mem, np.repeat(np.array(old["logs"]["project"]["memory"])[:, None], 15, 1))
                raw[method] = K.paired(success)
                logs[method] = dict(actions=act.tolist(), memory=mem.tolist(), prefix=shared.tolist(),
                                    calls=1+(k+2)*(8-k) if method in POLICIES[:2] else 1,
                                    seconds=elapsed)
            best = max((*K.CONTROLS, "command", "singleton"), key=lambda t: raw[t].mean())
            raw["best"] = raw[best]
            raw["ceiling_lead"] = raw["ceiling"] - raw["best"]
            for method in POLICIES[:2]:
                raw[method+"_lead"] = raw[method] - raw["best"]
                raw[method+"_margin"] = raw[method] - raw["recent"] - .7*(raw["full"]-raw["recent"])
            if when == 8:
                base = raw.copy()
            for key in ("projection", "secondary", "best", "projection_lead", "secondary_lead"):
                raw[key+"_change"] = raw[key] - base[key]
            metrics = E.C.summarize(raw)
            K.intervals(metrics, raw)
            results[k][when] = dict(best=best, metrics=metrics, logs=logs)
            print(k, when, best, {key:round(100*raw[key].mean(),2) for key in
                ("projection","secondary","command","singleton","best","projection_lead","ceiling_lead")}, flush=True)
    files = [Path(__file__), OUT/"goal_time.md", OUT/"capacity.json", Path(K.__file__),
             Path(E.__file__), Path(E.C.__file__), Path(E.L.__file__)]
    return dict(results=results, hashes={p.name:K.digest(p) for p in files}, numpy=np.__version__)


if __name__ == '__main__':
    result = run()
    with (OUT/'goal_time.json').open('x') as f:
        json.dump(result, f, allow_nan=False)
