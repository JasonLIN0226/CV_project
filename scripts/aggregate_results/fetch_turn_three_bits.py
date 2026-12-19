"""Construct and execute a three-bit per-package memory with known fixture response maps."""
from functools import lru_cache
from itertools import combinations
import json
from time import perf_counter

import numpy as np

from scripts.aggregate_results import fetch_turn_capacity as D
from scripts.aggregate_results import fetch_turn_stations as M

T = D.T


def policy(y,measure):
    """Choose a prefix before observing motion, then a suffix given that prefix's reading."""
    total = 0
    rules = []
    for goal in range(10):
        options = []
        for first in range(4):
            x = measure[goal//5,:,first]
            reading,ids = np.unique(x,axis=0,return_inverse=True)
            counts = np.zeros((len(reading),4),int)
            np.add.at(counts,ids.flatten(),y[:,first,:,goal].astype(int))
            ruleset = {tuple(map(int,k)):int(a) for k,a in zip(reading,counts.argmax(1))}
            options.append((int(counts.max(1).sum()),first,ruleset))
        score,i,suffix = max(options,key=lambda a:a[0])
        rules.append((i,suffix))
        total += score
    return total,rules


def merge(y,measure,start):
    groups = [tuple(np.flatnonzero(start==j)) for j in np.unique(start)]
    @lru_cache(None)
    def solve(group):
        idx = np.array(group)
        return policy(y[idx],measure[:,idx])
    def loss(pair):
        x,z = pair
        return solve(x)[0]+solve(z)[0]-solve(x+z)[0]
    while len(groups)>8:
        a,b = min(combinations(groups,2),key=loss)
        groups.remove(a)
        groups.remove(b)
        groups.append(a+b)
    code = np.empty(len(start),int)
    acts = np.empty((len(start),10),int)
    total = 0
    for j,group in enumerate(groups):
        score,pol = solve(group)
        total += score
        for z in group:
            code[z] = j
            for g,(first,suffix) in enumerate(pol):
                reading = tuple(measure[g//5,z,first])
                acts[z,g] = 4*first+suffix[reading]
    a = np.take_along_axis(y.reshape(len(start),16,10),acts[:,None,:],axis=1)
    assert int(a.sum())==total
    return total,code,acts


def construct(x,prior,labels):
    tables = np.zeros((8,8,256),np.uint8)
    nxt = prior.copy()
    relabel = np.zeros(18,int)
    relabel[prior] = labels
    np.testing.assert_array_equal(relabel[prior],labels)
    for t in reversed(range(8)):
        _,ids = np.unique(x[:,:t],axis=0,return_inverse=True)
        ids = ids.ravel()
        matrix = np.full((ids.max()+1,256),-1)
        matrix[ids,x[:,t]] = nxt
        assert np.all(matrix[ids,x[:,t]]==nxt)
        trans,colors = D.compatible(matrix)
        assert len(trans)<=8
        filled = trans.clip(min=0)
        tables[t,:len(trans)] = relabel[filled] if t==7 else filled
        nxt = colors[ids]
    assert np.all(nxt==0)
    for t in range(8):
        nxt = tables[t,nxt,x[:,t]]
    np.testing.assert_array_equal(nxt,labels)
    return tables


def packed(tables,x,ids):
    b,s = ids.shape
    assert s==8
    word = np.zeros((b,3),np.uint8)
    shift = np.arange(3)*8
    for t in range(8):
        for j in range(s):
            z = ids[:,j]
            buf = (word.astype(np.int64)<<shift).sum(1)
            old = (buf>>(3*j))&7
            new = tables[t,old,x[z,t]].astype(np.int64)
            buf = (buf&~(7<<(3*j)))|(new<<(3*j))
            word[:] = (buf[:,None]>>shift).astype(np.uint8)
    buf = (word.astype(np.int64)<<shift).sum(1)
    return (buf[:,None]>>(3*np.arange(8)))&7


def main():
    start = perf_counter()
    capacity = json.loads((T.OUT/"capacity.json").read_text())
    assert capacity["source"]==T.sha(D.__file__)
    control = json.loads((T.OUT/"compact_scores.json").read_text())["stats"]["corrected"]
    assert capacity["compact"]==T.sha(T.OUT/"compact_scores.json")
    data = T.measurements(T.read("dev"))
    y = T.utility(data,30,10).transpose(0,2,3,1,4).reshape(48,18,4,4,10)
    ids = M.assignments(48)
    rows = []
    for i,x in enumerate(data["tokens"]):
        z = capacity["rows"][i]["corrected"]
        prior = np.array(z["codes"])
        motion = np.rint(data["first"][i]*[2,2,1]).astype(int)
        total,code,commands = merge(y[i],motion,prior)
        tables = construct(x,prior,code)
        np.testing.assert_array_equal(packed(tables,x,ids[i]),code[ids[i]])
        best = round(z["success"]*180)
        limit = best-max(0,z["messages"]-8)
        assert total<=limit<=best
        rows.append(dict(code=code.tolist(),chosen=commands.tolist(),total=total,limit=limit,perfect=best))
    v = {k:np.array([r[k] for r in rows])/180 for k in ("total","limit","perfect")}
    for k in ("total","limit"):
        v[k+"_vs_filter"] = v[k]-np.array(control["families"])
    v["loss"] = v["perfect"]-v["total"]
    result = dict(stats={k:T.ci(r) for k,r in v.items()},rows=rows,writes=int(8*ids.size),
                  source=T.sha(__file__),plan=T.sha(T.OUT/"three_bits_plan.md"),seconds=perf_counter()-start,
                  capacity=T.sha(T.OUT/"capacity.json"),assignments=T.sha(M.__file__))
    print({k:(round(r["mean"]*100,4),np.round(np.array(r["ci"])*100,3)) for k,r in result["stats"].items()})
    print([(i,r["total"],r["limit"],r["perfect"]) for i,r in enumerate(rows) if r["total"]<r["perfect"]])
    with (T.OUT/"three_bits.json").open("x") as file:
        json.dump(result,file,allow_nan=False)


if __name__=="__main__":
    main()
