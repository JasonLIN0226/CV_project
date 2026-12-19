"""Stress register capacity under a two-round second shipment."""
import json
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans

from scripts.aggregate_results import fetch_dispatch2_register as R

A, F, M, W = R.A, R.F, R.M, R.W
ORDER = [0,2,4,6,1,3,5,7]


def dictionary(c, m, centers, kind, n):
    if n == 3:
        return R.dictionary(c, m, centers, kind)
    p = m.transpose(1, 0, 2)
    d = {"sensors": centers, "marginal": p[:16,16], "success": p[:16,:16,0]}[kind]
    w = np.bincount(c[:,1].ravel(), minlength=16)
    code = KMeans(n, n_init=10, random_state=17).fit(d, sample_weight=w).labels_
    values = np.stack([np.average(p[:16,:16,0][code==i], axis=0, weights=w[code==i])
                       for i in range(n)])
    return code, values


def mixed(x, book, bases):
    assert np.prod(bases)**2 <= 65536
    word = np.zeros(len(x), np.uint16)
    factor = 1
    for j in range(8):
        radix = bases[j//2]
        code, _ = book[radix]
        word += (factor*code[x[:,8+j] % 16]).astype(np.uint16)
        factor *= radix
    nchoices, levels = 1, 1
    for i,j in enumerate(ORDER):
        index = j//2
        radix = bases[index]
        _, values = book[radix]
        mask = np.prod(bases[:index], dtype=int)**2 if i<4 else 1
        current = word.astype(np.int64)
        pending = current % factor
        action = (current//factor) % nchoices
        pred = (current//factor//nchoices)/max(1,levels-1) if i else np.full(len(x), -1.)
        for k in (0,1):
            digit = pending//(mask*radix**k) % radix
            q = values[digit,x[:,j]%16]
            action = np.where(q>pred, 2*i+k, action)
            pred = np.maximum(q,pred)
        if i>=4:
            pending //= radix**2
            factor //= radix**2
        nchoices = 2*(i+1)
        levels = min(256, 65536//(nchoices*factor))
        assert levels>=2
        packed = pending + factor*(action + nchoices*np.rint((levels-1)*pred).astype(np.int64))
        assert 0<=packed.min() and packed.max()<65536
        word = packed.astype(np.uint16)
    out = word % 16
    return 2*np.take(ORDER, out//2) + out%2


def inspect(a, b, enc, design):
    ca, cb, centers = enc[:3]
    def physical(q):
        valid = q["contact"][...,0] & ~q["violation"]
        hit = (np.abs(M.features(q,design[0])).max(-1)<=1.)
        return (valid & hit)[...,None].astype(float)
    fit, check = physical(a), physical(b)
    x,y = A.assign(check,cb,128,72986)
    m = F.fitmap(ca,fit,centers)
    def agg(u):
        return u.reshape(len(cb),-1).mean(1)
    def score(pair):
        return agg(F.decisions(A.forecast(pair,m),y))
    r = dict(state=agg(y.max(1)),recent=check.mean((1,2,3)),full=score(x))
    order = list(range(8,16)) + ORDER
    z = x[:,order]
    v = A.terminal(m)
    for k in (0,1,2,14):
        values = A.backup(v,ca,order) if k==14 else [
            A.backup(v,ca,[0,0,0]+order[t+1:t+k+1])[0] for t in range(2,16)]
        r["reference" if k==14 else f"look{k}"] = score(A.retain(z,values))
    for kind in ("sensors","success","marginal"):
        book = {n:dictionary(ca,m,centers,kind,n) for n in (2,3)}
        for count in range(4):
            for delta in range(4 if count else 1):
                bases = np.roll([3]*count+[2]*(4-count), delta)
                idx = mixed(x,book,bases)
                r[kind+"_b"+"".join(map(str,bases))] = agg(y[np.arange(len(y)),idx])
    best = max([k for k in r if k not in ("state","full","reference")],key=lambda k:r[k].mean())
    r["lead"] = r["reference"]-r[best]
    r["history"] = r["full"]-r["recent"]
    r["margin"] = r["reference"]-r["recent"]-.7*r["history"]
    print(design,best,[round(r[k].mean()*100,1) for k in
          ("recent","full","reference",best,"lead","margin")],flush=True)
    return dict(best=best,design=design,summary={k:F.paired(v) for k,v in r.items()},
                families={k:v.tolist() for k,v in r.items()})


def main():
    t = perf_counter()
    q = json.loads((A.OUT/"register.json").read_text())
    designs = [[[["b",g,.05],["speed",s/2,s/2]]] for g in (.18,.23) for s in (.04,.06,.08)]
    a,b,enc = W.fitdata()
    adjacent = [R.inspect(a,b,enc,d) for d in designs]
    results = [inspect(a,b,enc,d) for d in designs+[item["design"] for item in q["results"]]]
    with (A.OUT/"interleave.json").open("x") as f:
        json.dump(dict(script=F.sha(__file__),plan=F.sha(A.OUT/"interleave.md"),
                       prior=F.sha(A.OUT/"register.json"),seconds=perf_counter()-t,
                       results=results,adjacent=adjacent),f,allow_nan=False)


if __name__ == "__main__":
    main()
