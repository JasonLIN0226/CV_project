"""Finite, simulator-free checks of the paired two-puck impulse screen."""
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scripts.aggregate_results import physical_fetch_impulse as I

J, F, OUT = I.J, I.F, I.C.OUT
DRAW = np.random.default_rng(191223).integers(0, 48, (20000, 48))
STREAM_GRID = [.0001, .0005, .001, .005, .01, .03, .1, .3, 1., 3.]
CONTROL = OUT/"impulse_controls.json"
CHECK = OUT/"impulse_checks.json"


def sources():
    files = [Path(__file__), Path(I.__file__), Path(J.__file__), Path(I.C.__file__),
             F.ROOT/"scripts/evaluate/physical_fetch_gru.py", CONTROL, OUT/"impulse_controls.md",
             OUT/"impulse_train.json",OUT/"impulse_dev.json",OUT/"collision_train.json",
             OUT/"collision_dev.json",OUT/"collision_model.json"]
    return {str(p.resolve().relative_to(F.ROOT)):F.sha(p) for p in files}


def interval(values):
    values = np.asarray(values)
    assert values.shape == (48,) and np.isfinite(values).all()
    return dict(mean=float(values.mean()), ci=np.quantile(values[DRAW].sum(1)/48,[.025,.975]).tolist(),
                families=values.tolist())


def levels(x, twin):
    """Direct signed arithmetic without encoding, independent of the bit operations."""
    z = np.zeros((len(x), 4 if twin else 2), int)
    index = np.arange(len(x))
    saturated = np.zeros(len(x),bool)
    for tok in x.astype(int).T:
        puck, reading = tok//128, tok%16
        if twin:
            for j, value in enumerate([reading%4, reading//4]):
                col = 2*puck+j
                new = z[index, col]+2*value-3
                z[index,col] = np.minimum(8,np.maximum(-7,new))
                saturated |= new != z[index,col]
        else:
            z[index,puck] += 2*reading-15
    return z, saturated


def instruments(a,b,mode,source,resolution,n):
    def measure(c):
        dx = np.zeros_like(c["instrument"][...,0])
        for j in (0,1):
            p = 3+3*j
            dx[:,j] = c["cal_traces"][:,j,:,:,-1,p]-c["cal_history"][:,j,-1,p,None,None]
        return dx,np.round(c["instrument"][...,source]/resolution)
    parts = []
    for training, obs in zip(measure(a),measure(b)):
        k = 4 if mode == "joint" else 16
        cuts = np.quantile(training,np.arange(1,k)/k,axis=(0,1,2))
        q = np.stack([np.searchsorted(cuts[:,i],obs[...,i],side="right") for i in range(8)],axis=-1)
        profiles = np.stack([np.column_stack([q[:,0,i],q[:,1,j]]) for i in range(3) for j in range(3)],axis=1)
        parts.append(profiles.reshape(-1,16))
    bins = 4*parts[0]+parts[1] if mode == "joint" else parts[int(mode == "force")]
    ids = np.repeat(b["order"][:,:n],9,axis=0)
    tokens = 16*ids+bins[np.arange(len(bins))[:,None],ids]
    raw, x, y = I.measured(a,b,mode,source,resolution,n)
    np.testing.assert_array_equal(raw,bins)
    np.testing.assert_array_equal(x,tokens)
    assert x.dtype == np.uint8
    return bins,x,y


def distances(bins,x,twin):
    d = np.zeros((len(x),len(bins)),np.int32)
    for token in x.astype(int).T:
        observed = token[:,None]%16
        training = bins.T[token//16]
        if twin:
            d += (observed//4-training//4)**2+(observed%4-training%4)**2
        else:
            d += (observed-training)**2
    return d


def prediction(d,y,gamma):
    log_weight = -gamma*d
    mass = np.exp(log_weight-log_weight.max(1,keepdims=True))
    result = (mass/mass.sum(1,keepdims=True)) @ y.reshape(len(y),-1).astype(float)
    assert np.isfinite(result).all()
    return result.reshape(-1,16,5)


def cv(d,y,grid):
    groups = np.arange(len(y))//9
    value = []
    for g in grid:
        total = 0.
        for j in range(6):
            fit = (groups%6)!=j
            p = prediction(d[np.ix_(~fit,fit)],y[fit],g)
            total += float(((p-y[~fit])**2).sum())
        value.append(total/y.size)
    return grid[np.argmin(value)],value


def score(y,choices):
    p = np.asarray(choices)
    assert p.shape==(len(y),5) and p.min()>=0 and p.max()<16
    return y[np.arange(len(y))[:,None],p,np.arange(5)].reshape(-1,45).mean(1)


def upper(y,choices):
    """One retained pair per history, versus a different pair after each late goal."""
    hit = y[np.arange(len(y))[:,None,None],choices,np.arange(5)]
    one = hit.sum(2).max(1)
    per_goal = hit.any(1).sum(1)
    state = y.any(1).sum(1)
    assert (one<=per_goal).all() and (per_goal<=state).all()
    same = (choices==choices[:,:1]).all(1)
    return dict(pair_bound=one.reshape(-1,9).sum(1)/45,
                pair_per_goal=per_goal.reshape(-1,9).sum(1)/45,
                state_bound=state.reshape(-1,9).sum(1)/45,
                invariant_action=same.reshape(-1,45).mean(1))


def fixed(x):
    n,t = x.shape
    idx = np.arange(n)
    first = np.tile([0,1],(n,1))
    result = dict(first=first, fifo=first+t-2, coverage=first*[0,t-1], contact=first)
    random = first.copy()
    rng = np.random.default_rng(191210)
    for j in range(2,t):
        r = rng.integers(j+1,size=n)
        random[r<2,r[r<2]] = j
    result["random"] = random
    speed = x.astype(int)//16%8
    response = x%16
    for k, priority in [("fastest",-speed),("medium_fast",np.minimum(abs(speed-3),abs(speed-6))),
                        ("high_response",-response.astype(int))]:
        result[k] = np.argsort(priority,axis=1,kind="stable")[:,:2]
    for k in range(8):
        order = np.argsort(abs(speed-k),axis=1,kind="stable")
        puck = np.take_along_axis(x//128,order,1)
        other = puck!=puck[:,:1]
        j = np.where(other.any(1),other.argmax(1),1)
        result["balanced_"+str(k)] = np.column_stack([order[:,0],order[idx,j]])
    return result


def streaming(x, xt, y, yt):
    z, held = levels(x,True)
    train, saturated = levels(xt,True)
    np.testing.assert_array_equal(z,I.packed(x,True))
    np.testing.assert_array_equal(train,I.packed(xt,True))
    d = ((train[:,None]-train[None])**2).sum(2)
    gamma, curve = cv(d, yt, STREAM_GRID)
    p = prediction(((z[:,None]-train[None])**2).sum(2),yt,gamma).argmax(1)
    return p,dict(gamma=gamma,brier=curve,train_clipped=int(saturated.sum()),dev_clipped=int(held.sum()),
                  order_sensitive=int((z!=levels(x[:,::-1],True)[0]).any(1).sum()))


def investigate(train,dev,key,row,gru):
    n,mode,source,resolution = key.split("_")
    n,source,resolution = int(n),int(source),float(resolution)
    twin = mode == "joint"
    bins, xt, yt = instruments(train,train,mode,source,resolution,n)
    _, x, y = instruments(train,dev,mode,source,resolution,n)
    d = distances(bins,xt,twin)
    np.testing.assert_array_equal(d,I.distance(bins,xt,twin))
    gamma, losses = cv(d,yt,list(map(float,row["cv"])))
    np.testing.assert_allclose(losses,list(row["cv"].values()),atol=1e-12,rtol=0)
    assert row["rate"] == gamma
    logs = row["logs"]
    raw = {k:score(y,v) for k,v in logs.items()}
    delta = {}
    def replay(k, choices):
        old = np.asarray(logs[k])
        result = np.asarray(choices)
        changed = int((old!=result).sum())
        if changed:
            delta[k] = dict(changed=changed, net=float((score(y,result)-score(y,old)).mean()))
        np.testing.assert_allclose(score(y,result),raw[k],atol=1.e-12,rtol=0)
    for k,tokens in (("recent",x[:,:0]),("full",x)):
        replay(k,prediction(distances(bins,tokens,twin),yt,gamma).argmax(1))
    for bank in (x,xt):
        np.testing.assert_array_equal(levels(bank,twin)[0],I.packed(bank,twin))
    fact = y.reshape(48,9,16,5)
    raw["history_gain"] = raw["full"]-raw["recent"]
    raw["joint_gain"] = fact.any(2).mean((1,2))-fact.mean(1).max(1).mean(1)
    passed = min(raw["joint_gain"].mean(),raw["history_gain"].mean())>=.15
    assert (row["best"] is not None)==passed
    report = dict(F1=bool(passed),gamma=gamma,changed=delta,intervals=len(row["metrics"]),
                  action_count=len(logs)*y.shape[0]*5)
    if passed:
        assert twin
        model = J.Model(bins,yt,gamma)
        model.error = distances(bins,np.arange(256)[:,None],True)
        for k, early in [("causal",False),("hindsight",True)]:
            choices, mem = I.C.reference(model,x,early)
            assert mem.nbytes == len(x)*(10 if early else 2)
            assert (mem[:,:,None] == np.repeat(x,5 if early else 1,axis=0)[:,None,:]).any(2).all()
            replay(k, choices)
        rules = fixed(x)
        for k,idx in rules.items():
            tokens = np.take_along_axis(x,idx,1)
            replay(k,prediction(distances(bins,tokens,True),yt,gamma).argmax(1))
        pred, report["stream"] = streaming(x,xt,y,yt)
        replay("stream",pred)
        for seed in I.SEEDS:
            r = gru.fit(xt,yt,x,seed=seed)
            saved = row["fits"][str(seed)]
            assert r["bytes"]==2 and r["epochs"]==60 and r["parameter_count"] == saved["parameters"]
            np.testing.assert_array_equal(r["state"],saved["state"])
            replay(f"gru_{seed}",r["decisions"])
        raw["gru"] = sum(raw[f"gru_{seed}"] for seed in I.SEEDS)/3
        best = max([*rules,"stream","recent","gru"],key=lambda k:raw[k].mean())
        assert best == row["best"]
        raw["gap"] = raw["causal"]-raw[best]
        raw["excess"] = raw["causal"]-(.7*raw["full"]+.3*raw["recent"])
        pairs = np.array(list(combinations(range(n),2)))
        choices = model.predict(x[:,pairs].reshape(-1,2)).argmax(1).reshape(len(x),len(pairs),5)
        assert (choices==np.asarray(logs["causal"])[:,None,:]).all(2).any(1).all()
        bounds = upper(y,choices)
        raw["pair_bound"] = bounds["pair_bound"]
        raw["headroom"] = raw["pair_bound"]-raw[best]
        assert (raw["pair_bound"]>=raw["causal"]-1.e-12).all()
        report["pairs_checked"] = len(pairs)*len(x)
        report["best"] = best
        diffs = dict(**bounds, causal=raw["causal"], gru=raw["gru"], stream=raw["stream"],
                     causal_minus_gru=raw["causal"]-raw["gru"], gap=raw["gap"],
                     pair_minus_causal=raw["pair_bound"]-raw["causal"],
                     pair_minus_gru=raw["pair_bound"]-raw["gru"], pair_minus_best=raw["headroom"],
                     room_after_threshold=raw["headroom"]-.10,
                     goal_aware_gain=bounds["pair_per_goal"]-raw["pair_bound"])
        report["paired"] = {k:interval(v) for k,v in diffs.items()}
    assert set(raw)==set(row["metrics"])
    err = 0.
    for k,values in raw.items():
        archived = row["metrics"][k]
        check = interval(values)
        for part in ("families","mean","ci"):
            err = max(err,float(abs(np.subtract(check[part],archived[part])).max()))
    assert err <= 1.e-12
    report["max_error"] = err
    print(key,report["F1"],report["max_error"],report["changed"], flush=True)
    return report


def run():
    if CHECK.exists():
        raise FileExistsError(CHECK)
    assert np.__version__=="1.26.4"
    sys.path.append(str(Path(sys.base_prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"))
    from scripts.evaluate import physical_fetch_gru as G
    start = perf_counter()
    hashes = sources()
    original = json.loads(CONTROL.read_text())
    assert original["source"]==F.sha(I.__file__) and original["protocol"]==F.sha(OUT/"impulse_controls.md")
    train,dev = (I.read(k) for k in ["train","dev"])
    assert not np.intersect1d(train["seed"],dev["seed"]).size
    for bank in (train,dev):
        np.testing.assert_array_equal(np.sort(bank["order"],1),np.tile(np.arange(16),(len(bank["seed"]),1)))
        delta = bank["trace"][...,-1,6:9]-bank["history"][:,None,None,-1,6:9]
        dist = np.linalg.norm(delta[...,None,:]-np.arange(.060,.261,.050)[:,None]*[1.,0.,0.],axis=-1)
        np.testing.assert_array_equal(dist,bank["distance"])
        np.testing.assert_array_equal((dist<.05)&~bank["violation"][...,None],bank["success"])
    comparison = json.loads((OUT/"collision_model.json").read_text())
    for n in [8,16]:
        bins, xt, yt = instruments(train,train,"motion",0,.1,n)
        _, x, y = instruments(train,dev,"motion",0,.1,n)
        reference = comparison["results"][str(n)]
        model,_ = I.model_for(bins,xt,yt,False)
        assert reference["inverse"]==model.gamma
        np.testing.assert_array_equal(model.predict(x).argmax(1),reference["actions"]["full"])
    results = {key:investigate(train,dev,key,record,G) for key,record in original["results"].items()}
    assert len(results)==16 and hashes==sources()
    receipt = dict(source=hashes,seconds=perf_counter()-start,numpy=np.__version__,torch=str(G.torch.__version__),
                   trials=len(results),gru_refits=sum(r["F1"] for r in results.values())*3,
                   actions=sum(r["action_count"] for r in results.values()),
                   pairs=sum(r.get("pairs_checked",0) for r in results.values()),
                   intervals=sum(r["intervals"] for r in results.values()),seed=191223,draws=20000,
                   folds="Each training reset and all nine siblings share one of six folds. Training-wide sensor cuts.",
                   results=results)
    with CHECK.open("x") as f:
        json.dump(receipt,f,allow_nan=False,indent=2)
    print(receipt["actions"],receipt["intervals"],receipt["pairs"],receipt["seconds"])


if __name__=="__main__":
    run()
