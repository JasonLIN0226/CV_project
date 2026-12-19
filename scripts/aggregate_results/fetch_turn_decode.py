"""Split physical performance loss into storage capacity, encoding and decision losses."""
import json
from time import perf_counter

import numpy as np
import torch

from scripts.aggregate_results import fetch_turn_three_bits as B

M,T = B.M,B.T
C = M.C


def ideal(y,readings,codes):
    """Maximize command return conditional on a fixture, code, goal and later feedback."""
    prefixes = np.zeros((4,10),int)
    total = 0
    for c in np.unique(codes):
        group = np.flatnonzero(codes==c)
        prefixes.fill(0)
        for g in range(10):
            for i in range(4):
                _,m = np.unique(readings[g//5,group,i],axis=0,return_inverse=True)
                for k in np.unique(m):
                    rows = group[m.ravel()==k]
                    prefixes[i,g] += y[rows,i,:,g].sum(0).max()
        total += prefixes.max(0).sum()
    return int(total)


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(1)
    paths = [T.OUT/(n+".json") for n in ("compact_scores","feedback","scores_30_10","three_bits","capacity")]
    compact,control,prior,three,capacity = [json.loads(f.read_text()) for f in paths]
    assert three["source"]==T.sha(B.__file__) and three["capacity"]==T.sha(paths[-1])
    assert all(r["total"]==r["limit"] for r in three["rows"])
    data = T.measurements(T.read("dev"))
    tr = T.measurements(T.read("train"))["tokens"].reshape(-1,8)
    x = data["tokens"].reshape(-1,8)
    yt = C.stack_outcomes(T.utility(data,30,10))
    y = yt.reshape(48,18,4,4,10)
    arm = control["results"]["8"]
    codes = dict(empty=np.zeros(864,int),filter=np.array(compact["codes"]))
    rate = dict(empty=compact["stats"]["react"]["families"],filter=compact["stats"]["corrected"]["families"])
    for seed in T.SEEDS:
        net = M.Cam.restore(lambda:C.G.Controller(10),T.WORK/f"gru_30_10_{seed}.pt",prior["times"][f"gru_{seed}"]["sha256"])
        base,stream = M.packed(net,x,yt,M.codebook(net,tr,3),8)
        np.testing.assert_allclose(base,arm["stats"][f"original_{seed}"]["families"])
        codes[f"gru_{seed}"] = stream[-1]
        rate[f"gru_{seed}"] = arm["stats"][f"corrected_{seed}"]["families"]
    ideal3 = np.array(three["stats"]["total"]["families"])
    perfect = np.array(three["stats"]["perfect"]["families"])
    estimates = {}
    for name,z in codes.items():
        v = []
        for j,code in enumerate(z.reshape(48,18)):
            movement = np.rint(data["first"][j]*[2,2,1]).astype(int)
            v.append(ideal(y[j],movement,code)/180)
        estimates[name] = np.asarray(v)
    for j,row in enumerate(three["rows"]):
        m = np.rint(data["first"][j]*[2,2,1]).astype(int)
        assert ideal(y[j],m,np.array(row["code"]))==row["total"]
        assert ideal(y[j],m,np.array(capacity["rows"][j]["corrected"]["codes"]))==row["perfect"]
    for d in (rate,estimates):
        d["gru"] = np.mean([d[f"gru_{s}"] for s in T.SEEDS],0)
    result = {}
    for name,ideal_fixed in estimates.items():
        r = np.asarray(rate[name])
        assert np.all((r<=ideal_fixed+1e-10)&(ideal_fixed<=ideal3+1e-10))
        fields = dict(score=r,ideal=ideal_fixed,capacity=perfect-ideal3,encoding=ideal3-ideal_fixed,
                      decision=ideal_fixed-r,information=ideal_fixed-estimates["empty"],
                      excess=(ideal_fixed-r)-(ideal3-ideal_fixed),total=perfect-r)
        np.testing.assert_allclose(fields["capacity"]+fields["encoding"]+fields["decision"],fields["total"])
        result[name] = {k:T.ci(v) for k,v in fields.items()}
        print(name,{k:np.round(100*np.array([u["mean"],*u["ci"]]),3).tolist() for k,u in result[name].items()})
    files = [*paths,T.OUT/"decoding_plan.md"]
    receipt = dict(sources={p.name:T.sha(p) for p in files},stats=result,seconds=perf_counter()-start,
                   source=T.sha(__file__),packed=T.sha(M.__file__),codes={k:v.tolist() for k,v in codes.items()})
    with (T.OUT/"decoding.json").open("x") as f:
        json.dump(receipt,f,allow_nan=False)


if __name__=="__main__":
    main()
