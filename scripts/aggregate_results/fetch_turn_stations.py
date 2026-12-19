"""Upper bound for allocating two records to multiple requests, with packed states."""
from itertools import combinations
import json
import numpy as np
import torch
from scipy.spatial import cKDTree
from scripts.aggregate_results import fetch_turn as T
from scripts.aggregate_results import fetch_turn_controls as C
from scripts.aggregate_results import fetch_turn_camera as Cam


def subset_returns(model,x,y):
    out = []
    for k in (0,1,2):
        ids = np.array(list(combinations(range(x.shape[1]),k)),dtype=int)
        cmd = model(x[:,ids].reshape(len(x)*len(ids),k)).argmax(1).reshape(len(x),-1,10)
        out.append(np.take_along_axis(y,cmd,1).mean(-1))
    return out


def bound(tables,states):
    n,_,s = states.shape
    v = [u.reshape(n,18,-1)[np.arange(n)[:,None,None],states].max(-1) for u in tables]
    default = v[0].sum(-1)
    one = np.sort(np.maximum(v[1]-v[0],0.),-1)
    gains = np.maximum(one[:,:,-2:].sum(-1), (v[2]-v[0]).max(-1))
    return (default+gains)/s


def assignments(n):
    rng = np.random.default_rng(44601)
    seq = rng.random((n,32,8,18)).argsort(3).transpose(0,1,3,2).reshape(n,32*18,8)
    for s in range(8):
        assert np.all(np.sort(seq[:,:,s].reshape(n,32,18),2)==np.arange(18))
    return seq


def codebook(gru,train,k):
    a = torch.tensor(train)
    state = gru.initial(len(a))
    samples = [state.numpy().astype(float)]
    for item in a.unbind(1):
        state = gru.step(state,item)
        samples.append(state.numpy().astype(float))
    h = np.concatenate(samples)
    points,weights = np.unique(h,axis=0,return_counts=True)
    size = min(len(points),1<<k)
    rng = np.random.default_rng(336+k)
    anchors = points[rng.choice(len(points),size,replace=False,p=weights/weights.sum())]
    for _ in range(15):
        nearest = cKDTree(anchors).query(points)[1]
        counts = np.bincount(nearest,weights,minlength=size)
        for j in range(2):
            z = np.bincount(nearest,weights*points[:,j],minlength=size)
            anchors[:,j] = np.where(counts>0,z/np.maximum(counts,1),anchors[:,j])
    return np.rint(anchors).astype(np.uint8)


def grid(bits):
    axes = [np.rint(np.linspace(1,255,2**k)).astype(np.uint8) for k in ((bits+1)//2,bits//2)]
    return np.stack(np.meshgrid(*axes),-1).reshape(-1,2)


@torch.no_grad()
def packed(gru,x,y,centers,stations):
    bits = 24//stations
    assert len(centers)<=2**bits
    index = cKDTree(centers)
    state = gru.initial(len(x))
    codes = []
    for token in torch.tensor(x).unbind(1):
        continuous = gru.step(state,token).numpy()
        z = index.query(continuous)[1]
        state = torch.tensor(centers[z])
        codes.append(z)
    act = gru.logits(gru.unpack(state)).argmax(1).numpy()
    return C.score(y,act).mean(1).reshape(-1,18).mean(1),np.array(codes)


def audit_packing(gru,x,states,centers,codes):
    n,b,s = states.shape
    bits = 24//s
    word = np.zeros((n,b,3),np.uint8)
    shift = np.arange(3)*8
    query = cKDTree(centers)
    for t in range(8):
        for j in range(s):
            rows = np.arange(n)[:,None]*18+states[:,:,j]
            value = np.sum(word.astype(np.int64)<<shift,axis=2)
            address = (value>>(bits*j)) & ((1<<bits)-1)
            prev = torch.tensor(centers[address.ravel()]) if t else gru.initial(n*b)
            nxt = gru.step(prev,torch.tensor(x[rows,t].ravel()))
            z = query.query(nxt.numpy())[1].reshape(n,b)
            np.testing.assert_array_equal(z,codes[t,rows])
            value = (value & ~(((1<<bits)-1)<<(bits*j))) | (z<<(bits*j))
            word = (value[:,:,None]>>shift).astype(np.uint8)
    assert word.nbytes==3*n*b


def rules(model,x,y,states):
    n,b,s = states.shape
    out = {}
    rows = np.arange(n)[:,None,None]*18+states
    empty = model(x[:,:0]).argmax(1)
    base = C.score(y,empty).mean(-1)[rows]
    mag = np.where(x%16==15,0,np.abs(x.astype(int)%16-7))
    selected = np.argmax(mag,1)
    cmd = model(x[np.arange(len(x)),selected,None]).argmax(1)
    turn = C.score(y,cmd).mean(-1)[rows]
    v = base.copy()
    v[:,:,:2] = turn[:,:,:2]
    out["turn"] = v.mean((1,2))
    rng = np.random.default_rng(4162+s)
    ids = np.tile(np.arange(2),(n,b,1))
    for i in range(2,8*s):
        replace = rng.integers(0,i+1,(n,b))
        for k in range(2):
            ids[:,:,k] = np.where(replace==k,i,ids[:,:,k])
    total = base.sum(2)
    for j in range(s):
        which = ids%s==j
        for k in (1,2):
            p,q = np.where(which.sum(2)==k)
            if not len(p):
                continue
            index = rows[p,q,j]
            trials = ids[p,q][which[p,q]].reshape(-1,k)//s
            mem = x[index[:,None],trials]
            a = model(mem).argmax(1)
            total[p,q] += C.score(y[index],a).mean(1)-base[p,q,j]
    out["reservoir"] = total.mean(1)/s
    return out


def main():
    torch.set_num_threads(1)
    train,dv = [T.measurements(T.read(k)) for k in ("train","dev")]
    tr,x = [m["tokens"].reshape(-1,8) for m in (train,dv)]
    y = C.stack_outcomes(T.utility(dv,30,10))
    base = json.loads((T.OUT/"scores_30_10.json").read_text())
    n = len(x)//18
    states = assignments(n)
    raw = {s:{} for s in (2,4,8)}
    for seed in T.SEEDS:
        net = Cam.restore(C.Outcomes,T.WORK/f"world_30_10_{seed}.pt",base["times"][f"model_{seed}"]["sha256"])
        gru = Cam.restore(lambda:C.G.Controller(10),T.WORK/f"gru_30_10_{seed}.pt",base["times"][f"gru_{seed}"]["sha256"])
        model = C.Frozen(net)
        tables = subset_returns(model,x,y)
        for s,row in raw.items():
            st = states[:,:,:s]
            val = bound(tables,st)
            row[f"upper_{seed}"] = val.mean(1)
            for k,v in rules(model,x,y,st).items():
                assert np.all(v<=row[f"upper_{seed}"]+1e-10)
                row[f"{k}_{seed}"] = v
            for name,centers in [("grid",grid(24//s)),("codebook",codebook(gru,tr,24//s))]:
                rates,codes = packed(gru,x,y,centers,s)
                audit_packing(gru,x,st[:,:18],centers,codes)
                row[f"{name}_{seed}"] = rates
            print(s,seed,{k:round(v.mean()*100,2) for k,v in row.items() if k.endswith(str(seed))},flush=True)
    results = {}
    for s,row in raw.items():
        for name in ("upper","turn","reservoir","grid","codebook"):
            row[name] = np.mean([row[f"{name}_{seed}"] for seed in T.SEEDS],0)
        for name in ("recent","full","project","react"):
            row[name] = np.array(base["stats"][name]["families"])
        top = max(("turn","reservoir","grid","codebook","react"),key=lambda k:row[k].mean())
        row["upper_lead"] = row["upper"]-row[top]
        row["recovery_margin"] = row["upper"]-row["recent"]-.7*(row["full"]-row["recent"])
        recovery = float((row["upper"]-row["recent"]).mean()/(row["full"]-row["recent"]).mean())
        results[s] = dict(best=top,recovery=recovery,scores={k:T.ci(v) for k,v in row.items()})
    with (T.OUT/"stations.json").open("x") as f:
        json.dump(dict(results=results,plan=T.sha(T.OUT/"stations.md"),source=T.sha(__file__),
                       original=T.sha(T.OUT/"scores_30_10.json")),f,allow_nan=False)


if __name__=="__main__":
    main()
