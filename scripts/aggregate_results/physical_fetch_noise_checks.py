"""Recompute the fixed synthetic-noise diagnostic before accessing evaluation labels."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import erfc, logsumexp

from scripts.aggregate_results import physical_fetch_likelihood_checks as A
from scripts.aggregate_results import physical_fetch_noise as N

T, H, OUT, F = N.T, N.H, N.C.OUT, N.F
DEST = OUT/"noise_checks.json"
SEEDS = (17,29,43)
NAMES = ("matched","mismatched","rounded","fast")


def sources():
    files = [Path(p) for p in (__file__,A.__file__,N.__file__,T.__file__,T.K.__file__,
                               H.__file__,H.P.__file__)]
    files += [OUT/k for k in ("noise.md","noise.json","replicate.md","replicate.json",
                              "replicate_banks.json","length_train.json","collision_train.json")]
    return {str(x.resolve().relative_to(F.ROOT)):F.sha(x) for x in files}


def integrate(x0,s,labels,u,t):
    """Gaussian bin integration via the complementary error function in log space."""
    classes = np.searchsorted(A.EDGES[1:-1],labels,side="right")
    result = np.empty((*t.shape,8))
    for k in np.unique(t):
        profile, offset = np.where(s==k)
        support = x0[profile,offset]
        delta = np.abs(u[t==k][:,None]-support)
        p = .5*(erfc((delta-.5)*np.sqrt(2))-erfc((delta+.5)*np.sqrt(2)))
        assert (p>=0).all() and (p<=1).all()
        with np.errstate(divide="ignore"):
            logs = np.log(p).sum(2)
        for j in range(8):
            rows = classes[profile]==j
            assert rows.any()
            result[...,j][t==k] = logsumexp(logs[:,rows],axis=1)-np.log(rows.sum())
    assert np.isfinite(result).all()
    ref = N.evidence(x0,s,labels,u,t)
    err = float(abs(result-ref).max())
    assert err < 1.e-10
    return result,err


def fast(address,n):
    tag,row,tick = address
    idx = np.argsort(-(tag[:,:n].astype(int)%128),axis=1,kind="stable")
    puck = np.take_along_axis(tag//128,idx,axis=1)
    diff = puck!=puck[:,:1]
    second = np.where(diff.any(1),diff.argmax(1),1)
    hit = np.column_stack([idx[:,0],idx[np.arange(len(tag)),second]])
    return tuple(np.take_along_axis(x,hit,axis=1) for x in (tag,row,tick))


def decode(state,outcome,fixture,prior):
    state["evidence"] -= state["evidence"].max(2,keepdims=True)
    params = A.decode(state,prior,1.)
    y = outcome.predict(A.features(params,fixture))
    return y.reshape(-1,16,5).argmax(1),np.exp(params[:,1::2])


def infer(train,td,draws,rest):
    # No development profiles, decisions, outcomes or calibrated hyperparameters are passed in.
    labels = np.log(train["profiles"]).reshape(-1,2)
    prior = labels.mean(0)
    sig,s,z,_ = A.measurements(td)
    template = td["motion"][...,2:10,1].reshape(-1,40,8)/.0001
    np.testing.assert_array_equal(np.rint(template),sig)
    model = H.fit_inverse(z,labels)
    outcome = T.P.fit_outcome(A.join(np.log(train["profiles"])),A.current(train["history"]),train["success"])
    pred = {n:{} for n in A.PREFIXES}
    err = {}
    for seed in (None,*SEEDS):
        motion = draws["motion"].copy()
        if seed is not None:
            motion[...,1] += np.random.default_rng(seed).normal(0,.00005,size=motion.shape[:-1])
        np.testing.assert_array_equal(motion[...,0],draws["motion"][...,0])
        u,t,feat,address = A.measurements(dict(draws,motion=motion))
        mu = model.predict(feat.reshape(-1,feat.shape[-1]))[:,0].reshape(-1,40)
        old,_ = A.lookup(sig,s,labels[:,1],u,t,.1)
        method = {"clean" if seed is None else f"mismatched_{seed}":old}
        if seed is not None:
            for name,x in (("matched",template),("rounded",sig)):
                key = f"{name}_{seed}"
                method[key],err[key] = integrate(x,s,labels[:,1],u,t)
        for name,ll in method.items():
            for n,state in A.summaries(address,ll,mu):
                pred[n][name] = decode(state,outcome,rest,prior)
                if name.startswith("matched_"):
                    tag,i,j = fast(address,n)
                    state2 = np.zeros(len(tag),A.STATE)
                    for k in (0,1):
                        row,tick = i[:,k],j[:,k]
                        A.update(state2,tag[:,k],ll[row,tick],mu[row,tick])
                    pred[n][f"fast_{seed}"] = decode(state2,outcome,rest,prior)
    return pred,err


def check(n,forecasts,saved,original,b):
    y = b["success"].reshape(-1,16,5)
    actual_mass = A.join(b["profiles"]).reshape(-1,4)[:,1::2]
    data = dict(ceiling=y.any(1).reshape(48,45).mean(1),recent=A.assess(y,original["actions"]["recent"]))
    assert set(forecasts)==set(saved["actions"])|{"clean"}
    for name,(p,mass) in forecasts.items():
        decisions = original["actions"]["likelihood"] if name=="clean" else saved["actions"][name]
        np.testing.assert_array_equal(p,decisions)
        if name.startswith("mismatched_"):
            np.testing.assert_array_equal(p,original["actions"]["noise_"+name.split("_")[1]])
        data[name] = A.assess(y,p)
        if name!="clean":
            data[name+"_kg"] = np.abs(mass-actual_mass).reshape(48,18).mean(1)
    for name in NAMES:
        for suffix in ("","_kg"):
            data[name+suffix] = sum(data[f"{name}_{s}{suffix}"] for s in SEEDS)/3
    data.update(recovery=data["matched"]-data["mismatched"],over_fast=data["matched"]-data["fast"],
                over_rounded=data["matched"]-data["rounded"],headroom=data["ceiling"]-data["matched"],
                clean_minus_matched=data["clean"]-data["matched"])
    assert set(data)==set(saved["metrics"])
    error = A.intervals(data,saved["metrics"])
    details = {k:A.interval(v) for k,v in data.items() if not any(c.isdigit() for c in k)}
    print(n,error,details["matched"]["mean"],details["recovery"]["ci"],flush=True)
    return dict(checked_actions=len(saved["actions"])*len(y)*5,checked_intervals=len(data),
                max_error=error,paired=details)


def run():
    if DEST.exists():
        raise FileExistsError(DEST)
    start = perf_counter()
    hashes = sources()
    train,td = H.read("train")
    bank,draws = T.read()
    assert not np.intersect1d(train["seed"],bank["seed"]).size
    visible = {k:draws[k] for k in ("motion","order","commands","seed")}
    forecasts,err = infer(train,td,visible,A.current(bank["history"]))
    original = json.loads((OUT/"replicate.json").read_text())
    saved = json.loads((OUT/"noise.json").read_text())
    assert saved["source"]==F.sha(N.__file__) and saved["protocol"]==F.sha(OUT/"noise.md")
    assert original["source"]==F.sha(T.__file__) and original["protocol"]==F.sha(OUT/"replicate.md")
    results = {n:check(n,v,saved["results"][str(n)],original["results"][str(n)],bank)
               for n,v in forecasts.items()}
    assert hashes==sources()
    result = dict(source=hashes,seconds=perf_counter()-start,numpy=np.__version__,log_likelihood_max_error=err,
                  actions=sum(v["checked_actions"] for v in results.values()),
                  intervals=sum(v["checked_intervals"] for v in results.values()),
                  draws=20000,seed=191223,noise_seeds=SEEDS,results=results)
    with DEST.open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)


if __name__=="__main__":
    run()
