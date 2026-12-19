"""Training-only fixed-compatible inventory using two physical racks."""
import json
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans

from scripts.aggregate_results import fetch_dispatch2_waves as W

A, F, M = W.A, W.F, W.M
SCHEDULE = list(range(16, 32)) + list(range(16))


def episodes(c, outcomes, reps=128):
    n = len(c)
    rng = np.random.default_rng(72986)
    ids = rng.random((n, reps, 2, 8)).argsort(-1)
    obs = np.take_along_axis(c[:, None], ids, 3)
    obs = obs.reshape(n//2, 2, reps, 2, 8).transpose(0, 2, 3, 1, 4).reshape(-1, 32)
    x = (8*np.arange(32) + obs).astype(np.uint8)
    y = outcomes[np.arange(n)[:, None, None], ids[:, :, 0], ids[:, :, 1]]
    y = y.reshape(n//2, 2, reps, 8, 1).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 1)
    return x, y


def forecast(x, m):
    status = np.full((len(x), 32), 8, dtype=int)
    status[np.arange(len(x))[:, None], x >> 3] = x % 8
    return m[status[:, :16], status[:, 16:]]


def terminal(m):
    tag = np.arange(256)
    margin = np.where((tag < 128)[:, None], m[tag % 8, 8], m[8, tag % 8])
    single = np.maximum(margin, m[8, 8])
    v = np.maximum(single[:, None], single[None, :])
    left, right = np.nonzero(((tag[:, None] >> 3) + 16) == (tag[None, :] >> 3))
    v[left, right] = np.maximum(m[8, 8], m[left % 8, right % 8])
    v[right, left] = v[left, right]
    return v[..., 0]


def values(terminal_value, ca, horizon):
    p = np.stack([np.bincount(ca[:, i].ravel(), minlength=8) for i in (0, 1)])
    p = p/p.sum(1, keepdims=True)
    def advance(v, j):
        u = v[:, j*8:j*8+8]
        out = np.zeros_like(v)
        for k, w in enumerate(p[j//16]):
            out += w*np.maximum(v, np.maximum(u[:, k, None], u[None, :, k]))
        return out
    if horizon == 30:
        result = [terminal_value]
        for j in reversed(SCHEDULE[3:]):
            result.append(advance(result[-1], j))
        return result[::-1]
    result = []
    for i in range(2, 32):
        v = terminal_value
        for j in reversed(SCHEDULE[i+1:i+1+horizon]):
            v = advance(v, j)
        result.append(v)
    return result


def dictionary(c, m, centers, kind):
    p = m[..., 0].T
    f = {"sensors": centers, "success": p[:8, :8], "marginal": p[:8, 8:]}[kind]
    w = np.bincount(c[:, 1].ravel(), minlength=8)
    code = KMeans(2, n_init=10, random_state=17).fit(f, sample_weight=w).labels_
    q = np.stack([np.average(p[:8, :8][code == k], axis=0, weights=w[code == k]) for k in (0, 1)])
    return code, q


def register(x, code, q, calibrated):
    word = np.zeros(len(x), np.uint16)
    for t in range(16):
        word |= code[x[:, t+16] % 8].astype(np.uint16) << t
    levels = np.array([-1.])
    for k in range(1, 17):
        prev = word.astype(np.int64)
        base = 2**(17-k)
        pending = prev % base
        action = prev//base % max(k-1, 1)
        score = levels[prev//base//max(k-1, 1)]
        current = q[pending & 1, x[:, k-1] % 8]
        action = np.where(current > score, k-1, action)
        score = np.maximum(current, score)
        count = (2**k)//k
        levels = (np.linspace(q.min(), q.max(), count) if calibrated
                  else np.linspace(0., 1., count))
        quant = np.searchsorted((levels[1:] + levels[:-1])/2, score)
        packed = (pending >> 1) + (base//2)*(action+k*quant)
        assert 0 <= packed.min() and packed.max() < 65536
        word = packed.astype(np.uint16)
    return word % 16


def inspect(a, b, enc, design):
    ca, cb, centers = enc[:3]
    def feasible(q):
        valid = q["contact"][..., 0] & ~q["violation"]
        hit = (np.abs(M.features(q, design[0])).max(-1) <= 1.)
        return (valid & hit)[..., None].astype(float)
    fit, check = feasible(a), feasible(b)
    x, y = episodes(cb, check)
    z = x[:, SCHEDULE]
    m = F.fitmap(ca, fit, centers)
    def agg(u):
        return u.reshape(len(cb)//2, -1).mean(1)
    def score(pair):
        return agg(F.decisions(forecast(pair, m), y))
    recent = check.mean((1, 2, 3)).reshape(-1, 2)
    r = dict(state=agg(y.max(1)), uniform=recent.mean(1), common=recent.max(1), full=score(z),
             fifo=score(z[:, -2:]), first=score(z[:, :2]), coverage=score(z[:, [0, -1]]))
    v = terminal(m)
    test = np.array([(i,j) for i in range(256) for j in range(i+1, 256) if i//8 != j//8])
    assert np.allclose(v[test[:, 0], test[:, 1]], forecast(test, m).max(1)[:, 0])
    for k in (0, 1, 2, 30):
        r["reference" if k == 30 else f"look{k}"] = score(A.retain(z, values(v, ca, k)))
    for name in ("sensors", "success", "marginal"):
        code, q = dictionary(ca, m, centers, name)
        for flag in (False, True):
            pick = register(x, code, q, flag)
            r[f"{name}_{'cal' if flag else 'uniform'}"] = agg(y[np.arange(len(x)), pick])
    best = max([k for k in r if k not in ("state","full","reference")], key=lambda k:r[k].mean())
    r["lead"] = r["reference"] - r[best]
    r["history"] = r["full"] - r["common"]
    r["margin"] = r["reference"] - r["common"] - .7*r["history"]
    print(design, best, [round(100*r[k].mean(),1) for k in
          ("common", "full", "reference", best, "lead", "margin")], flush=True)
    return dict(design=design, best=best, summary={k:F.paired(u) for k,u in r.items()},
                families={k:u.tolist() for k,u in r.items()})


def main():
    t = perf_counter()
    a, b, _ = W.fitdata()
    enc = F.encode(a,b,3)
    q = json.loads((A.OUT/"register.json").read_text())
    results = [inspect(a,b,enc,item["design"]) for item in q["results"]]
    with (A.OUT/"inventory.json").open("x") as f:
        json.dump(dict(script=F.sha(__file__), plan=F.sha(A.OUT/"inventory.md"),
                       prior=F.sha(A.OUT/"register.json"), seconds=perf_counter()-t,
                       results=results), f, allow_nan=False)


if __name__ == "__main__":
    main()
