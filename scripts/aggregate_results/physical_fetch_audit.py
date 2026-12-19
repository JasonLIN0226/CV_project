"""Read-only replay of two FetchSlide calibration banks and the original controls."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from scripts.aggregate_results import physical_fetch_controls as C
from scripts.aggregate_results import physical_fetch_filter as F
from scripts.aggregate_results import physical_fetch_filter_belief as B

OUT, WORK, ROOT = C.OUT, C.F.WORK, C.F.ROOT
N = {"train":96, "dev":48}
SEEDS = {"constant":{"train":17300, "dev":17500}, "patches":{"train":19200, "dev":19400}}
GOALS = np.arange(240,481,60)/1000.
SPEEDS = np.arange(5,21)/20.
CHECK = np.testing.assert_array_equal


def require(ok, label):
    if not ok:
        raise ValueError(label)


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def read(name):
    return json.loads((OUT/f"{name}.json").read_text())


def launch_id(seed, sibling):
    return (int(seed)+7+3*sibling)%16


def physical_data(kind, split):
    name = split if kind=="constant" else "patches_"+split
    meta = read(name)
    path = WORK/f"{name}.npz"
    protocol = OUT/("protocol.md" if kind=="constant" else "patches.md")
    m = N[split]
    start = SEEDS[kind][split]
    hashes = dict(bank=digest(path),protocol=digest(protocol),receipt=digest(OUT/f"{name}.json"),
                  launcher=digest(ROOT/"scripts/evaluate/physical_fetch_launch.py"))
    require(meta["n"]==m and meta["split"]==split and meta["sha256"]==hashes["bank"] and
            meta["protocol"]==hashes["protocol"] and meta["shots"]==m*6*17 and
            meta["repeated"]==m*6, "bank metadata")
    if kind=="constant":
        require(meta["script"]==hashes["launcher"] and meta["first_seed"]==start and
                meta["simulator"]=="FetchSlide-v4" and meta["launch_controls"]==26 and
                meta["matched_recent"]==m, "constant provenance")
        CHECK(meta["speeds"],SPEEDS)
        CHECK(meta["goals"],GOALS)
    else:
        hashes["patches"] = digest(ROOT/"scripts/evaluate/physical_fetch_patches.py")
        require(meta["launcher"]==hashes["launcher"] and meta["source"]==hashes["patches"]
                and meta["seed"]==start, "patch provenance")
    with np.load(path,allow_pickle=False) as src:
        d = dict(src)
    CHECK(d["seed"],np.arange(start,start+m))
    CHECK(np.sort(d["sequence"],axis=1),np.tile(np.arange(16),(m,1)))
    CHECK(d["recent"],np.repeat(d["history"][:,-1:, :],6,axis=1))
    require(d["trace"].shape==(m,6,16,26,10) and d["history"].shape==(m,4,6)
            and d["success"].shape==(m,6,16,5) and d["success"].dtype==bool
            and all(np.isfinite(v).all() for v in d.values()), "bank shape or finiteness")
    for field in ("initial","state","history","recent","sequence","mu","trace","success"):
        hashes[field] = hash_array(d[field])
    return d, meta, hashes


def outcomes(d, center, half):
    t = d["trace"]
    drive = np.where(SPEEDS[:,None]*np.arange(1,27)<=4.45+1e-12,SPEEDS[:,None],0.)
    CHECK(t[...,9],np.broadcast_to(drive,t[...,9].shape))
    same(d["effort"],np.square(t[...,9]).sum(-1))
    pos = t[...,3:6]
    invalid = ((np.abs(pos[...,:2]-center)>half).any(-1)|(pos[...,2]<.39)).any(-1)
    CHECK(invalid,d["violation"])
    CHECK(d["end"],t[..., -1,3:9])
    displacement = pos[..., -1,:]-d["recent"][:,:,None,3:]
    CHECK(d["dx"],displacement[...,0])
    offset = np.zeros((5,3))
    offset[:,0] = GOALS
    distance = np.sqrt(np.sum(np.square(displacement[...,None,:]-offset),axis=-1))
    same(distance,d["distance"])
    CHECK((distance<.05)&~invalid[...,None],d["success"])


def ties(y):
    require(y.ndim == 4 and y.dtype==bool, "expect Boolean success table")
    counts = y.sum(2)
    possible = counts > 0
    optimal = y | ~possible[:,:,None,:]
    common_mask = optimal.all(1)
    shared = common_mask.any(1)
    per_goal_best = possible.mean(1)
    single = y.mean(1).max(1)
    CHECK(shared,per_goal_best==single)
    return dict(ceiling=per_goal_best.mean(1), best_common=single.mean(1),
                no_shared_optimum=(~shared).mean(1), changed=int((~shared).sum()),
                shared_with_success=int((shared & possible.any(1)).sum()),
                all_fail=int((~possible.any(1)).sum()), failed_cases=int((counts==0).sum()),
                tied_successes=int((counts>1).sum()), common_mask_sha256=hash_array(common_mask))


def audit_replay(kind,split,d):
    from scripts.evaluate import physical_fetch_launch as L, physical_fetch_patches as P
    versions=[L.gym.__version__,L.gr.__version__,L.mj.__version__,np.__version__]
    require(versions==read(split)["versions"],"physics environment")
    e = L.env()
    require(e.n_substeps==20 and e.model.opt.timestep==.002 and e.distance_threshold==.05, "physics settings")
    table=e.model.body("table0")
    outcomes(d,table.pos[:2],e.model.geom(table.geomadr[0]).size[:2])
    ids=[]
    for i,seed in enumerate(d["seed"].tolist()):
        if "_mujoco_step" in vars(e):
            del e._mujoco_step
        L.surface(e,.1)
        rng=np.random.default_rng(seed)
        initial=L.setup(e,seed,rng)
        CHECK(initial,d["initial"][i])
        if kind=="constant":
            mu=np.array([.04,.065,.09,.12,.16,.2])*rng.uniform(.97,1.03,6)
        else:
            mu=np.exp(rng.uniform(np.log(.03),np.log(.25),(6,3)))
        CHECK(mu,d["mu"][i])
        CHECK(rng.permutation(16),d["sequence"][i])
        history=np.stack([e.step(np.zeros(4))[0]["observation"][:6] for _ in range(6)])[-4:]
        CHECK(history,d["history"][i])
        state=L.snapshot(e)
        CHECK(state,d["state"][i])
        for j in reversed(range(6)):
            if kind=="constant":
                L.surface(e,mu[j])
            else:
                P.track(e,history[-1,3],mu[j])
            L.restore(e,state)
            CHECK(L.snapshot(e),state)
            CHECK(L.sensor(e),d["recent"][i,j])
            k=launch_id(seed,j)
            require(k!=(seed+j)%16,"originally repeated ID")
            shot=L.shot(e,state,SPEEDS[k])
            for field in ("trace","distance","effort","end","violation","dx","success"):
                CHECK(shot[field],d[field][i,j,k])
            ids.append((seed,j,k))
    require(len(ids)==6*N[split] and len(set(ids))==len(ids), "incomplete replay")
    return dict(environment=versions, matched_snapshots=len(d["seed"]), matched_restores=len(ids),
                decision_launch_counts=np.bincount([k for _,_,k in ids],minlength=16).tolist(),
                replay_sha256=hash_array(np.array(ids,dtype="<i8")), exact_launches=len(ids))


def physics(kind,split):
    d,meta,hashes=physical_data(kind,split)
    z=ties(d["success"])
    same(z["ceiling"].mean(), meta["ceiling"])
    same(z["best_common"].mean(), meta["common"])
    if kind=="constant":
        same(z["ceiling"]-z["best_common"],meta["family_gain"])
        same(d["violation"].mean(),meta["any_violation"])
    result=audit_replay(kind,split,d)
    result.update(hashes=hashes, families=N[split], table_rows=int(d["dx"].size),
                  terms=int(d["success"].size), violations=int(d["violation"].sum()),
                  ties={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in z.items()})
    return result


def rates(y,a):
    actions=np.asarray(a)
    require(actions.shape==(len(y),5) and actions.dtype.kind in "iu" and
            (actions>=0).all() and (actions<16).all(), "action IDs")
    taken=y[np.arange(len(y))[:,None], actions, np.arange(5)]
    return taken.reshape(-1,6,5).mean((1,2))


def intervals(scores, raw):
    n=len(next(iter(raw.values())))
    indices=np.random.default_rng(191223).choice(n,(20000,n))
    weights=np.bincount((indices+n*np.arange(20000)[:,None]).ravel(),minlength=20000*n).reshape(-1,n)/n
    values=[]
    for k,row in scores.items():
        if k in raw:
            v=raw[k]
        else:
            a,b=k.split("_minus_")
            v=raw[a]-raw[b]
        same(row["families"],v)
        same(row["mean"],v.mean())
        values.append(v)
    boot=np.einsum("bf,kf->bk",weights,np.stack(values))
    limits=np.quantile(boot,[.025,.975],axis=0).T
    same([r["ci"] for r in scores.values()],limits)
    return len(scores)


def tokens(d):
    # Restrict to the actual schedule and empirical axial travel.
    idx=d["sequence"][:,:8].repeat(6,axis=0)
    dist=np.take_along_axis(d["dx"].reshape(-1,16),idx,axis=1)
    ids=(idx*16+np.floor(dist/.05).clip(0,15)).astype(np.uint8)
    CHECK(ids,C.tokens(d))
    return ids


def simple(x, pilot=False):
    i=np.broadcast_to(np.arange(8),(len(x),8))
    actions=x.astype(int)//16
    bins=x.astype(int)%16
    def two(key):
        return np.argsort(-key,axis=1,kind="stable")[:,:2]
    if pilot:
        pick=two(-np.random.default_rng(18336).random(i.shape))
    else:
        pick=i[:,:2].copy()
        rng=np.random.default_rng(191210)
        for j in range(2,8):
            slots=rng.integers(j+1,size=len(x))
            for s in (0,1):
                pick[slots==s,s]=j
    ids=dict(full=i,fifo=i[:,6:],first=i[:,:2],coverage=i[:,[0,7]],random=pick,
             fastest=two(actions),motion=two(bins))
    if not pilot:
        ids.update(contact=two((bins>0).astype(int)),
                   medium_fast=two(-np.minimum(abs(actions-8),abs(actions-14))))
    return {k:np.take_along_axis(x,v,axis=1) for k,v in ids.items()}


class Decoder:
    def __init__(self, train):
        self.bins=np.floor(train["dx"].reshape(-1,16)/.05).clip(0,15).astype(int)
        self.y=train["success"].reshape(-1,80).astype(float)

    def predict(self,x):
        batches=[]
        for begin in range(0,len(x),512):
            obs=x[begin:begin+512].astype(int)
            error=np.square(self.bins.T[obs//16]-obs[:,:,None]%16).sum(1)
            probs=np.exp(-1.3*(error-error.min(1,keepdims=True)))
            probs/=probs.sum(1,keepdims=True)
            batches.append((probs @ self.y).reshape(len(obs),16,5))
        return np.concatenate(batches)

    def streaming(self,train,x):
        mean=self.bins.mean(0)
        spread=np.maximum(self.bins.std(0),.5)
        def code(speed,obs):
            increments=np.rint(50*(obs-mean[speed])*spread[speed]).astype(int)
            state=np.zeros(len(obs),int)
            for step in increments.T:
                state=np.clip(state+step,-32768,32767)
            return state
        bank=np.stack([code(a,self.bins[:,a]) for a in train["sequence"][:,:8]])
        history=code(x//16,x%16)
        actions=[]
        for m in history:
            weights=np.exp(-.5*np.square((bank-m)/65.)).sum(0)
            actions.append((weights@self.y).reshape(16,5).argmax(0))
        return np.stack(actions),history


def reference(model,tokens,early):
    stream=np.repeat(tokens,5 if early else 1,axis=0)
    state=stream[:,:2]
    tie_count=0
    steps=[]
    for obs in stream[:,2:].T:
        pool=np.column_stack((state,obs))
        full=model.predict(pool)
        pairs=np.stack([np.delete(pool,j,axis=1) for j in range(3)],axis=1)
        actions=model.predict(pairs.reshape(-1,2)).argmax(1).reshape(-1,3,5)
        benefit=full[np.arange(len(pool))[:,None,None],actions,np.arange(5)]
        value=benefit[np.arange(len(pool)),:,np.arange(len(pool))%5] if early else benefit.mean(2)
        tie_count+=int(np.sum((value==value.max(1,keepdims=True)).sum(1)>1))
        drops=value.argmax(1)
        steps.append(drops)
        state=pairs[np.arange(len(pool)),drops]
    actions=model.predict(state).argmax(1)
    if early:
        actions=actions[np.arange(len(stream)),np.arange(len(stream))%5].reshape(-1,5)
    return actions,state,dict(writes=sum(map(len,steps)),ties=tie_count,
                              drops_sha256=hash_array(np.array(steps)),pair_sha256=hash_array(state))


def fixed(kind, train,dev):
    x=tokens(dev)
    y=dev["success"].reshape(-1,16,5)
    decoder=Decoder(train)
    selected=simple(x)
    controls=read(kind+"_controls")
    require(controls["source"]==digest(C.__file__) and controls["protocol"]==digest(OUT/"controls.md")
            and controls["data"]==kind, "controller archive")
    selected["recent"]=x[:,:0]
    actions={k:decoder.predict(v).argmax(1) for k,v in selected.items()}
    checks={}
    for key in ("causal","hindsight"):
        a,mem,checks[key]=reference(decoder,x,key=="hindsight")
        actions[key]=a
        CHECK(mem,controls["methods"][key]["mem"])
    actions["streaming"],state=decoder.streaming(train,x)
    checks["streaming_state_sha256"]=hash_array(state.astype(np.int16))
    require(set(controls["methods"])==set(actions),"controller coverage")
    for k,a in actions.items():
        row=controls["methods"][k]
        require(row["bytes"]=={"recent":0,"full":8}.get(k,2) and
                row["calls_per_case"]=={"causal":25,"hindsight":125}.get(k,1), "decoder work")
        CHECK(row["decisions"],a)
    z=ties(dev["success"])
    raw={k:rates(y,a) for k,a in actions.items()}
    for k in ("ceiling","best_common","no_shared_optimum"):
        raw[k]=z[k]
    raw["state_gain"]=raw["ceiling"]-raw["best_common"]
    raw["history_gain"]=raw["full"]-raw["recent"]
    raw["reference_gain"]=raw["causal"]-raw["recent"]
    values=[]
    for i,j in combinations(range(8),2):
        p=decoder.predict(x[:,[i,j]]).argmax(1)
        values.append(y[np.arange(len(y))[:,None],p,np.arange(5)].mean(1))
    bound=np.stack(values).max(0).reshape(-1,6).mean(1)
    require((bound+1e-12>=raw["causal"]).all() and (bound<=raw["ceiling"]+1e-12).all(),"pair bound")
    raw["privileged_pair"]=bound
    eligible=sorted(set(actions)-{"causal","hindsight","full"})
    best=max(eligible,key=lambda k:raw[k].mean())
    require(controls["best_fixed_or_streaming"]==best,"strongest rule")
    raw["reference_gap"]=raw["causal"]-raw[best]
    raw["pair_bound"]=bound-raw[best]
    raw["factual_bound"]=raw["ceiling"]-raw[best]
    require(controls["scores"].keys()==raw.keys(), "controller estimates")
    checks.update(intervals=intervals(controls["scores"],raw), best=best,
                  decisions=sum(a.size for a in actions.values()),
                  success={k:v.mean() for k,v in raw.items()},
                  private_bound_trials=28*len(y), archive=digest(OUT/f"{kind}_controls.json"))
    if kind=="constant":
        initial=read("screen")
        require(initial["source"]==digest(C.F.__file__) and
                initial["hashes"]=={s:digest(OUT/f"{s}.json") for s in N}, "first screen provenance")
        prev={k:decoder.predict(v).argmax(1) for k,v in simple(x,True).items()}
        prev.update(recent=actions["recent"],streaming=actions["streaming"])
        require(prev.keys()==initial["selected"].keys(),"first screen coverage")
        base={k:rates(y,p) for k,p in prev.items()}
        for k,p in prev.items():
            CHECK(initial["selected"][k],p)
            base["headroom_"+k]=raw["ceiling"]-base[k]
        for k in ("ceiling","best_common","no_shared_optimum","state_gain","history_gain"):
            base[k]=raw[k]
        checks["first_screen"]=dict(archive=digest(OUT/"screen.json"),
            decisions=sum(a.size for a in prev.values()),intervals=intervals(initial["scores"],base))
    return raw,checks


def gru_replay():
    from scripts.evaluate import physical_fetch_gru as G
    result={}
    for kind in SEEDS:
        train,dev=(physical_data(kind,s)[0] for s in N)
        archived=read(kind+"_gru")
        tx,dx=tokens(train),tokens(dev)
        require(archived["code"]==digest(G.__file__) and
                archived["source"]==digest(Path(__file__).with_name("physical_fetch_gru_eval.py")), "GRU provenance")
        rows={}
        for seed in F.SEEDS:
            saved=archived["fits"][str(seed)]
            run=G.fit(tx,train["success"].reshape(-1,16,5),dx,seed=seed)
            for key in ("seed","bytes","epochs","threads","updates","parameter_count","batch_size",
                        "writes","action_tables","torch"):
                require(saved[key]==run[key], "GRU "+key)
            CHECK(run["state"],saved["state"])
            CHECK(run["decisions"],saved["decisions"])
            rows[str(seed)]=dict(state=hash_array(run["state"]), actions=hash_array(run["decisions"].astype("<i8")),
                                 torch=run["torch"], updates=run["updates"])
        result[kind]=dict(fits=rows,archive=digest(OUT/f"{kind}_gru.json"))
    return dict(source=digest(__file__),models=result)


def compact(kind,train,dev,raw,gru):
    x=tokens(dev)
    y=dev["success"].reshape(-1,16,5)
    saved=read(kind+"_gru")
    require(gru["archive"]==digest(OUT/f"{kind}_gru.json"),"GRU archive")
    g={}
    for seed,r in saved["fits"].items():
        conf=gru["fits"][seed]
        require(conf["actions"]==hash_array(np.array(r["decisions"],dtype="<i8"))
                and conf["state"]==hash_array(np.array(r["state"],dtype=np.uint8)), "GRU action receipt")
        g[seed]=rates(y,r["decisions"])
    g["average"]=np.mean(list(g.values()),axis=0)
    g["recent"]=raw["recent"]
    raw["gru"]=g["average"]
    n=intervals(saved["results"],g)
    first=read("filter_"+kind)
    second=read("filter_belief_"+kind)
    inputs=[F._archive(kind,s)[1] for s in N]
    hashes={k:digest(OUT/f"{kind}_{k}.json") for k in ("controls","gru")}
    require(first["source"]==digest(F.__file__) and first["launch"]==digest(C.F.__file__)
            and first["protocol"]==digest(OUT/"filter.md") and second["source"]==digest(B.__file__)
            and second["protocol"]==digest(OUT/"filter_belief.md")
            and second["filters"]==digest(OUT/f"filter_{kind}.json"),"filter code")
    for receipt in (first,second):
        require(receipt["inputs"]==inputs and receipt["archives"]==hashes and receipt["surface"]==kind,
                "input mismatch")
    hashes.update(filters=second["filters"],belief=digest(OUT/f"filter_belief_{kind}.json"))
    bins=C.F.bins(train).reshape(-1,16)
    outcomes_train=train["success"].reshape(-1,16,5)
    states={}
    for method, receipt in (("support",first),("prototype",first),("belief",second)):
        values=[]
        for seed in ([None] if method=="support" else F.SEEDS):
            key=method if seed is None else f"{method}_{seed}"
            archive=receipt["fits"][str(seed) if method=="belief" else key]
            run=(B.fit(bins,outcomes_train,x,seed) if method=="belief" else
                 F.fit(bins,outcomes_train,x,method=method,seed=17 if seed is None else seed))
            for field in ("bytes","seed","writes","action_tables","states","shared_array_bytes"):
                require(run[field]==archive[field],"mismatched "+field)
            CHECK(run["decisions"],archive["decisions"])
            CHECK(run["state"],archive["state"])
            raw[key]=rates(y,run["decisions"])
            values.append(raw[key])
            states[key]=hash_array(run["state"])
        raw[method]=np.mean(values,axis=0)
    for receipt in (first,second):
        n+=intervals(receipt["scores"],raw)
    return dict(inputs=inputs,hashes=hashes,gru=gru["fits"],intervals=n,states=states,
                rechecked_decisions=int(len(y)*5*(len(g)-2+len(states))))


def audit(refits):
    require(refits["source"]==digest(__file__),"mixed audit versions")
    results={}
    for kind in SEEDS:
        train,dev=(physical_data(kind,s)[0] for s in N)
        require(not np.intersect1d(train["seed"],dev["seed"]).size,"reused family")
        raw,control=fixed(kind,train,dev)
        filters=compact(kind,train,dev,raw,refits["models"][kind])
        initial=control.get("first_screen",dict(intervals=0, decisions=0))
        print(kind,"controller replay passed",flush=True)
        phys={}
        for split in N:
            phys[split]=physics(kind,split)
            print(kind,split,phys[split]["exact_launches"],"fresh launches",flush=True)
        results[kind]=dict(physics=phys,control=control,filters=filters,
                           decisions=control["decisions"]+filters["rechecked_decisions"]+initial["decisions"],
                           intervals=control["intervals"]+filters["intervals"]+initial["intervals"])
    return dict(source=digest(__file__),banks=results,bootstrap=dict(draws=20000,seed=191223,groups=48),
                exact_launches=sum(p["exact_launches"] for b in results.values() for p in b["physics"].values()),
                decisions=sum(v["decisions"] for v in results.values()),
                intervals=sum(v["intervals"] for v in results.values()))


if __name__=="__main__":
    if sys.argv[1:]==["--gru"]:
        print(json.dumps(gru_replay(),allow_nan=False))
    elif sys.argv[1:]==["--audit"]:
        result=audit(json.load(sys.stdin))
        out=OUT/"audit.json"
        serialized=json.dumps(result,indent=2,allow_nan=False)+"\n"
        if out.exists():
            require(out.read_text()==serialized,"different audit in place")
        else:
            with out.open("x") as f:
                f.write(serialized)
        print("Verified",result["exact_launches"],"physical launches",result["decisions"],"decisions",
              result["intervals"],"intervals")
    else:
        raise SystemExit("Pipe the --gru receipt to --audit using the documented interpreters.")
