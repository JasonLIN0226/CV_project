"""Sensor ceilings and smallest optimal message alphabets on finite FetchPush fixtures."""
from collections import Counter
from functools import lru_cache
import json
from time import perf_counter

import numpy as np

from scripts.aggregate_results import fetch_turn as T


def maximal(sets):
    out = []
    for a in sorted(set(sets)-{0},key=lambda x:(-x.bit_count(),x)):
        if not any((a&b)==a for b in out):
            out.append(a)
    return out


def cover(n,sets):
    full = (1<<n)-1
    options = [[s for s in sets if s>>j&1] for j in range(n)]
    if not all(options):
        raise ValueError("Uncovered observation")
    order = sorted(range(n),key=lambda j:len(options[j]))

    @lru_cache(None)
    def solve(left):
        if not left:
            return ()
        j = next(k for k in order if left>>k&1)
        return min(((s,)+solve(left&~s) for s in options[j]),key=len)
    masks = solve(full)
    return np.array([next(j for j,s in enumerate(masks) if s>>k&1) for k in range(n)])


def compatible(x):
    """One state per row. A negative value denotes an unspecified output."""
    rows = []
    assignment = []
    for q in x:
        i = next((i for i,r in enumerate(rows) if np.all((q==r)|(q<0)|(r<0))),len(rows))
        if i==len(rows):
            rows.append(q.copy())
        else:
            rows[i] = np.maximum(rows[i],q)
        assignment.append(i)
    return np.asarray(rows),np.array(assignment)


def stream(x,labels):
    digits = []
    codes = labels.copy()
    sizes = [int(codes.max()+1)]
    for t in reversed(range(x.shape[1])):
        prev,ids = np.unique(x[:,:t],axis=0,return_inverse=True)
        ids = ids.ravel()
        tokens,rank = np.unique(x[:,t],return_inverse=True)
        transitions = np.full((len(prev),len(tokens)),-1,int)
        transitions[ids,rank] = codes
        assert np.array_equal(transitions[ids,rank],codes)
        matrix,colors = compatible(transitions)
        codes = colors[ids]
        digits.append((tokens,matrix))
        sizes.append(len(matrix))
    assert np.all(codes==0)
    for t,(tokens,matrix) in enumerate(reversed(digits)):
        codes = matrix[codes,np.searchsorted(tokens,x[:,t])]
        assert np.all(codes>=0)
    np.testing.assert_array_equal(codes,labels)
    return sizes[::-1]


def optimal(y,group,branch):
    """One goal. Shape of y is (settings, first strokes, suffixes)."""
    n = int(group.max()+1)
    cost = np.zeros((n,y.shape[1]),int)
    constraints = []
    for i in range(y.shape[1]):
        b = branch[:,i]
        legal = []
        for measurement in np.unique(b):
            allowed = [(1<<n)-1]*y.shape[2]
            for c in np.unique(group[b==measurement]):
                cnt = y[(group==c)&(b==measurement),i].sum(0)
                cost[c,i] += cnt.max()
                for j in np.flatnonzero(cnt<cnt.max()):
                    allowed[j] &= ~(1<<int(c))
            legal.append(maximal(allowed))
        constraints.append(legal)
    best = cost.max(1)
    options = []
    for i,branches in enumerate(constraints):
        viable = [sum(1<<int(j) for j in np.flatnonzero(cost[:,i]==best))]
        for masks in branches:
            viable = maximal(a&b for a in viable for b in masks)
        options.extend(viable)
    return best,maximal(options)


def evaluate(x,outcomes,branch):
    n,_,_,goals = outcomes.shape
    _,group = np.unique(x,axis=0,return_inverse=True)
    group = group.ravel()
    count = int(group.max()+1)
    options = [(1<<count)-1]
    expected = []
    for g in range(goals):
        best,possible = optimal(outcomes[...,g],group,branch[g])
        options = maximal(s&t for s in options for t in possible)
        expected.append(best)
    code = cover(count,options)
    labels = code[group]
    sizes = stream(x,labels)
    observed = np.zeros((count,goals),int)
    actions = np.full((n,goals),-1,int)
    for g in range(goals):
        for msg in np.unique(labels):
            idx = np.flatnonzero(labels==msg)
            plans = []
            for i in range(outcomes.shape[1]):
                val = outcomes[idx,i,:,g]
                b = branch[g,idx,i]
                j = np.empty(len(idx),int)
                for k in np.unique(b):
                    j[b==k] = val[b==k].sum(0).argmax()
                plans.append((int(val[np.arange(len(idx)),j].sum()),i,j))
            _,i,j = max(plans,key=lambda p:p[0])
            actions[idx,g] = outcomes.shape[2]*i+j
            np.add.at(observed[:,g],group[idx],outcomes[idx,i,j,g].astype(int))
    np.testing.assert_array_equal(observed,np.stack(expected,1))
    return dict(classes=count,messages=int(code.max()+1),success=float(observed.sum()/(n*goals)),
                sizes=sizes,codes=labels.tolist(),actions=actions.tolist())


def main():
    start = perf_counter()
    data = T.measurements(T.read("dev"))
    y = T.utility(data,30,10).transpose(0,2,3,1,4).reshape(48,18,4,4,10)
    f = json.loads((T.OUT/"compact_scores.json").read_text())["stats"]
    rows = []
    for idx,x in enumerate(data["tokens"]):
        movement = np.rint(data["first"][idx]*[2,2,1]).astype(int)
        branch = np.zeros((10,18,4),int)
        for face in range(2):
            for i in range(4):
                _,ids = np.unique(movement[face,:,i],axis=0,return_inverse=True)
                branch[5*face:5*face+5,:,i] = ids.reshape(1,-1)
        rows.append(dict(committed=evaluate(x,y[idx],np.zeros_like(branch)),
                         corrected=evaluate(x,y[idx],branch)))
    p = np.asarray(f["state"]["families"])
    stats = {}
    for kind in ("committed","corrected"):
        a = [row[kind] for row in rows]
        v = np.asarray([z["success"] for z in a])
        diff = v-np.array(f[kind]["families"])
        assert np.all(diff>=-1e-12) and np.all(v<=p+1e-12)
        raw = np.asarray([z["messages"] for z in a])
        peak = np.asarray([max(z["sizes"]) for z in a])
        assert np.all(peak>=raw)
        stats[kind] = dict(oracle=T.ci(v),loss=T.ci(p-v),headroom=T.ci(diff),
                           messages=dict(Counter(row["messages"] for row in a)),
                           streaming=dict(Counter(max(row["sizes"]) for row in a)),
                           three_final=int((raw<=8).sum()),three_stream=int((peak<=8).sum()))
        print(kind,{k:([round(v["mean"]*100,3),np.round(np.array(v["ci"])*100,3).tolist()] if "mean" in v else v)
                    for k,v in stats[kind].items() if type(v)==dict})
    assert all(row["corrected"]["success"]>=row["committed"]["success"] for row in rows)
    record = dict(stats=stats,rows=rows,seconds=perf_counter()-start,source=T.sha(__file__),
                  base=T.sha(T.__file__),plan=T.sha(T.OUT/"capacity_plan.md"),
                  compact=T.sha(T.OUT/"compact_scores.json"),data=T.sha(T.OUT/"dev.json"))
    with (T.OUT/"capacity.json").open("x") as file:
        json.dump(record,file,allow_nan=False)


if __name__=="__main__":
    main()
