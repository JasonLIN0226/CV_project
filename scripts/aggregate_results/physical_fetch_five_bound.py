"""Upper bounds for selecting at most two of the first five clean calibration trials."""
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn

from scripts.aggregate_results import physical_fetch_replicate as T

K,H,C,F,P = T.K,T.H,T.C,T.F,T.P
OUT = C.OUT
DEST = OUT/"five_bound.json"
PLAN = OUT/"five_bound.md"
SUBSETS = tuple(s for n in (0,1,2) for s in combinations(range(5),n))
ROWS = np.arange(432)
FAMILIES = np.random.default_rng(191223).integers(0,48,(20_000,48))
NAMES = ("mean","likelihood")
RECORD = np.dtype([("tag","u1"),("motion","<i2",(26,2))],align=False)


def provenance():
    scripts = [__file__,T.__file__,K.__file__,H.__file__,P.__file__,C.__file__,H.R.__file__]
    paths = [Path(s) for s in scripts]+[OUT/n for n in ("replicate.json","replicate.md","replicate_banks.json",
              "likelihood.json","likelihood.md","length_model.md","length_train.json","collision_train.json")]
    return {str(p.resolve().relative_to(F.ROOT)):F.sha(p) for p in paths}


def train():
    bank,d = H.read("train")
    params = np.log(bank["profiles"])
    labels = params.reshape(-1,2)
    prior = labels.mean(0)
    xx = H.inputs(d)
    model = H.fit_inverse(xx,labels)
    dual = H.fit_summary(xx,labels,d,prior)
    geom = P.fixture(bank["history"])
    physical = P.crossed(params)
    outcome = P.fit_outcome(physical,geom,bank["success"])
    x,s = K.traces(d)
    return dict(physics=physical.reshape(-1,4),prior=prior,inverse=model,dual=dual,geometry=geom.mean(0),
                outcome=outcome,signatures=x,commands=s,mass=labels[:,1],seed=bank["seed"])


def inputs(d):
    # Gather before quantizing or running either inverse. Later sensor values are never read.
    family = ROWS//9
    puck, k = np.divmod(d["order"][family,:5],40)
    profile = np.where(puck==0,(ROWS%9)[:,None]//3,(ROWS%3)[:,None])
    tag = 128*puck+d["commands"][family[:,None],puck,k]
    x = d["motion"][family[:,None],puck,profile,k]
    records = np.zeros((len(ROWS),5),RECORD)
    records["tag"] = tag
    records["motion"] = H.R.pack(x,.0001)
    assert np.all(records["tag"]%128) and np.all(np.diff(np.sort(tag,axis=1),axis=1)>0)
    assert RECORD.itemsize==105 and records[:,:2].nbytes==210*len(ROWS)
    return records


def inverse(records, trained):
    amp = records["tag"]%128
    paths = H.R.unpack(records["motion"],.0001)
    z = P.sensor_features(paths,None,"motion")
    x = np.concatenate([amp[...,None].astype(float)/100,z],axis=2)
    obs = trained["inverse"].predict(x.reshape(-1,x.shape[-1])).reshape(len(ROWS),5,2)
    ll = K.loglike(trained["signatures"],trained["commands"],trained["mass"],
                   records["motion"][:,:,2:10,1].astype(np.int32),amp,.1)
    return obs,ll


def parameters(name,obs,tag,ll,prior):
    if name=="mean":
        return H.summarize(obs,tag,prior)
    state,mu,count = K.states(ll,tag,obs,tag.shape[1])
    assert (state.nbytes+mu.nbytes+count.nbytes)==146*len(tag)
    m = np.log(K.posterior(state,1.))
    f = mu/np.maximum(1,count)
    return np.stack((np.where(count,f,prior[0]),np.where(count,m,prior[1])),axis=-1).reshape(-1,4)


def enumerate_decoders(obs,tag,ll,trained,geometry):
    tables = {}
    costs = {}
    for name in NAMES:
        start = perf_counter()
        params = np.stack([parameters(name,obs[:,s],tag[:,s],ll[:,s],trained["prior"]) for s in SUBSETS],axis=1)
        np.testing.assert_array_equal(params[:,0],np.tile(trained["prior"],(len(tag),2)))
        tables[name] = H.evaluate(trained["outcome"],params,geometry).reshape(len(ROWS),16,16,5)
        costs[name] = dict(tables=len(ROWS)*len(SUBSETS), seconds=perf_counter()-start)
        assert np.isfinite(tables[name]).all()
    # Both frozen decoders use the same arithmetic mean of friction and the same no-data prior.
    np.testing.assert_array_equal(tables["mean"][:,0],tables["likelihood"][:,0])
    return tables, costs


def take_two(tags,key):
    speed = (tags%128).astype(int)
    if key in ("first","last","coverage"):
        pair = {"first":[0,1],"last":[-2,-1],"coverage":[0,-1]}[key]
        return np.tile(np.arange(tags.shape[1])[pair],(len(tags),1))
    if key in ("fast","slow"):
        return np.argsort(-speed if key=="fast" else speed,axis=1,kind="stable")[:,:2]
    target = int(key.split("_")[1])
    order = np.argsort(abs(speed-target),axis=1,kind="stable")
    actors = np.take_along_axis(tags//128,order,axis=1)
    other = actors!=actors[:,:1]
    second = np.where(other.any(1),other.argmax(1),1)
    return np.column_stack((order[:,0],order[ROWS,second]))


def encode(idx):
    code = np.zeros((5,5),int)
    for i,pair in enumerate(SUBSETS[6:],6):
        code[pair] = i
    assert (idx[:,0]!=idx[:,1]).all() and idx.min()>=0 and idx.max()<5
    return code[tuple(np.sort(idx,axis=1).T)]


def fixed(tags):
    result = {}
    for key in ("first","last","coverage","fast","slow","one_40","one_55","one_70","one_85","one_95"):
        # Indices witness which raw records survive. Only their tags are needed for future priorities.
        mem = np.tile([0,1],(len(tags),1))
        for j in range(2,5):
            pool = np.column_stack([mem,np.full(len(tags),j)])
            ids = take_two(tags[ROWS[:,None],pool],key)
            mem = np.sort(pool[ROWS[:,None],ids],axis=1)
        global_pair = np.sort(take_two(tags,key),axis=1)
        np.testing.assert_array_equal(mem,global_pair)
        result[key] = encode(mem)
    result["random"] = encode(C.simple(tags)["random"])
    return result


def project(obs,tags,trained):
    # Recompute the causal mean reference on the five observed probes.
    mem = np.tile([0,1],(len(tags),1))
    drop = np.array([[1,2],[0,2],[0,1]])
    for j in range(2,5):
        pool = np.column_stack([mem,np.full(len(ROWS),j)])
        batch = []
        for ids in [pool,*[pool[:,p] for p in drop]]:
            i = (ROWS[:,None],ids)
            batch.append(H.summarize(obs[i],tags[i],trained["prior"]))
        probabilities = P.forecast(trained["outcome"],np.stack(batch,axis=1),
                                   np.broadcast_to(trained["geometry"],(len(mem),3)))
        actions = probabilities[:,1:].argmax(2)
        scores = np.take_along_axis(probabilities[:,0],actions,axis=1).mean(2)
        mem = pool[ROWS[:,None],drop[scores.argmax(1)]]
    return mem


def family(a):
    return np.asarray(a).reshape(48,-1).mean(1)


def interval(a):
    assert a.shape==(48,)
    return dict(mean=float(a.mean()),ci=np.quantile(a[FAMILIES].mean(1),[.025,.975]).tolist(),families=a.tolist())


def controls(obs,tags,ll,trained,geometry,tables,archive):
    start = perf_counter()
    preds = {"recent":P.marginal(trained["outcome"],geometry,trained["physics"]).reshape(-1,16,5).argmax(1)}
    for name,key in [("mean","mean34"),("likelihood","likelihood")]:
        z = parameters(name,obs,tags,ll,trained["prior"])
        preds[key] = H.evaluate(trained["outcome"],z,geometry).argmax(1)
    dual = H.summarize(obs,tags,trained["prior"],True)
    preds["two_regimes"] = H.evaluate(trained["outcome"],trained["dual"].predict(dual),geometry).argmax(1)
    reference = project(obs,tags,trained)
    np.testing.assert_array_equal(reference,archive["retained"])
    saved = fixed(tags)
    for name,probs in tables.items():
        p = probs.argmax(2)
        for key,ids in saved.items():
            preds[name+"_"+key] = p[ROWS,ids]
    preds["causal"] = tables["mean"].argmax(2)[ROWS,encode(reference)]
    for key in ("recent","mean34","causal","likelihood","fast_pair"):
        chosen = preds["likelihood_one_95" if key=="fast_pair" else key]
        np.testing.assert_array_equal(chosen,archive["actions"][key])
    return preds,dict(seconds=perf_counter()-start, reference=reference.tolist(),
                      chosen_subsets={k:v.tolist() for k,v in saved.items()},
                      archived_comparisons=5*len(ROWS)*5,causal_write_tables=12*len(ROWS),
                      final_tables_per_rule=len(ROWS),recent_marginal_tables=len(geometry)*len(trained["physics"]))


def outcomes(y,actions):
    return y[ROWS[:,None],actions,np.arange(5)]


def bounds(hits):
    # Integer goal counts preserve ties before grouping.
    count = hits.sum(2)
    share = count.max(1)
    aware = hits.any(1).sum(1)
    tied = count==share[:,None]
    assert (share<=aware).all()
    assert np.array_equal(share==aware,(hits==hits.any(1,keepdims=True)).all(2).any(1))
    values = dict(shared=family(share/5),goal_aware=family(aware/5),
                  gain_if_goal_known=family((aware-share)/5),no_shared_optimum=family(aware>share),
                  shared_tie=family(tied.sum(1)>1),shared_multiplicity=family(tied.sum(1)),
                  goal_aware_tie=family((hits==hits.any(1,keepdims=True)).sum(1)>1))
    return values,dict(shared_count=share.tolist(),aware_count=aware.tolist(),
                       shared_total=int(share.sum()),aware_total=int(aware.sum()),
                       tied_subsets=np.packbits(tied,axis=1,bitorder="little").tolist(),
                       successes=np.packbits(hits,axis=2,bitorder="little")[:,:,0].tolist())


def evaluate(y,tables,preds,archive):
    scored = {k:family(outcomes(y,p)) for k,p in preds.items()}
    ceiling = family(y.any(1))
    eligible = sorted(k for k in scored if k!="causal")
    strongest = max(eligible,key=lambda k:scored[k].mean())
    for key in ("recent","mean34","causal","likelihood","fast_pair","ceiling"):
        v = ceiling if key=="ceiling" else scored["likelihood_one_95" if key=="fast_pair" else key]
        np.testing.assert_allclose(v,archive["metrics"][key]["families"],rtol=0,atol=1.e-14)
    raw = dict(**scored,ceiling=ceiling,menu_gap=ceiling-scored[strongest])
    receipts = {}
    pools = {}
    for name,table in tables.items():
        choices = table.argmax(2)
        hits = y[ROWS[:,None,None],choices,np.arange(5)]
        ideal = table==table.max(2,keepdims=True)
        relaxed = (ideal & y[:,None]).any(2)
        assert (hits<=relaxed).all()
        raw[name+"_command_tie"] = family(ideal.sum(2)>1)
        pools[name] = hits
        pools[name+"_generous"] = relaxed
        raw[name+"_actions_changed_by_subset"] = family((choices!=choices[:,:1]).any(1))
        pair_only = bounds(hits[:,6:])[0]
        raw[name+"_exact_pair"] = pair_only["shared"]
        raw[name+"_goal_exact_pair"] = pair_only["goal_aware"]
        for k in ("empty","singleton","pair"):
            block = {"empty":slice(0,1),"singleton":slice(1,6),"pair":slice(6,16)}[k]
            raw[name+"_optimal_"+k] = family(hits[:,block].sum(2).max(1)==hits.sum(2).max(1))
        receipts[name+"_decisions"] = choices.tolist()
    pools["union"] = np.concatenate([pools["mean_generous"],pools["likelihood_generous"],
                                     outcomes(y,preds["recent"])[:,None,:]],axis=1)
    for name,hits in pools.items():
        v,receipt = bounds(hits)
        receipts[name] = receipt
        assert (v["goal_aware"]<=ceiling+1.e-12).all()
        if name in NAMES:
            assert (v["shared"]>=raw[name+"_exact_pair"]-1.e-12).all()
            policies = [k for k in preds if k.startswith(name+"_") or (k=="causal" and name=="mean")]
            for k in policies:
                p = outcomes(y,preds[k])
                assert (p.sum(1)<=hits.sum(2).max(1)).all()
            v["extra_from_shorter"] = v["shared"]-raw[name+"_exact_pair"]
        for criterion in ("shared","goal_aware"):
            for k in ("causal","likelihood","mean34","two_regimes",strongest):
                v[criterion+"_minus_"+k] = v[criterion]-scored[k]
            v[criterion+"_gap"] = v[criterion]-scored[strongest]
            v[criterion+"_above_threshold"] = v[criterion+"_gap"]-.10
        raw.update({name+"_"+k:z for k,z in v.items()})
    for k in NAMES:
        assert (raw[k+"_shared"]<=raw[k+"_generous_shared"]+1.e-12).all()
        assert (raw[k+"_generous_shared"]<=raw["union_shared"]+1.e-12).all()
    metrics = {k:interval(v) for k,v in raw.items()}
    for k,stat in C.summarize(raw).items():
        np.testing.assert_allclose(metrics[k]["ci"],stat["ci"],rtol=0,atol=1.e-14)
    return dict(metrics=metrics,receipts=receipts,strongest=strongest,eligible=eligible,
                control_actions={k:v.tolist() for k,v in preds.items()})


def run():
    if DEST.exists():
        raise FileExistsError(DEST)
    start = perf_counter()
    plan = PLAN.read_bytes().split(b"\n## Enumeration results")[0]
    hashes = provenance()
    original = json.loads((OUT/"replicate.json").read_text())
    assert original["source"]==F.sha(T.__file__) and original["protocol"]==F.sha(OUT/"replicate.md")
    assert original["dependencies"]==[F.sha(x) for x in (K.__file__,H.__file__,P.__file__)]
    ll_config = json.loads((OUT/"likelihood.json").read_text())
    assert ll_config["alpha"]==.1 and ll_config["power"]==1.
    trained = train()
    fit_time = perf_counter()-start
    print("trained",fit_time,flush=True)
    b,d = T.read()
    assert not np.intersect1d(b["seed"],trained["seed"]).size
    records = inputs(d)
    tags = records["tag"]
    geometry = P.fixture(b["history"])
    t = perf_counter()
    obs,ll = inverse(records,trained)
    inverse_seconds = perf_counter()-t
    tables,costs = enumerate_decoders(obs,tags,ll,trained,geometry)
    prior = original["results"]["5"]
    preds,log = controls(obs,tags,ll,trained,geometry,tables,prior)
    actual = b["success"].reshape(-1,16,5)
    results = evaluate(actual,tables,preds,prior)
    assert hashes==provenance()
    import hashlib
    results.update(sources=hashes,plan_sha256=hashlib.sha256(plan).hexdigest(),elapsed=perf_counter()-start,
                   sklearn=sklearn.__version__,numpy=np.__version__,prefix=5,subsets=SUBSETS,seed=191223,
                   families=48,draws=20000,training_seconds=fit_time,per_record_bytes=RECORD.itemsize,
                   budgets=dict(raw_pair=210, likelihood=146, mean34=34, two_regimes=68),
                   inverse_seconds=inverse_seconds, shot_estimates=len(tags)*5, decoder_costs=costs,
                   controls=log,simulator_interactions=0,selector_updates=0,
                   one_puck_seeds=b["seed"][(tags[::9]//128==tags[::9,:1]//128).all(1)].tolist())
    with DEST.open("x") as f:
        json.dump(results,f,allow_nan=False)
    print(results["strongest"],results["one_puck_seeds"],results["elapsed"])
    for k in ("likelihood","mean_shared","mean_shared_gap","mean_goal_aware_gap","likelihood_shared",
              "likelihood_shared_gap","likelihood_goal_aware_gap","union_shared_gap","union_goal_aware_gap"):
        item = results["metrics"][k]
        print(k,np.round(100*np.asarray([item["mean"],*item["ci"]]),3))


if __name__=="__main__":
    run()
