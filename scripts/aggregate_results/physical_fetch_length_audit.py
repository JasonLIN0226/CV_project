"""Independent E4 nested-probe reconstruction, split checks, exit exposure and replay."""
import argparse
from pathlib import Path
import json

import numpy as np

from scripts.aggregate_results import physical_fetch_collision_audit as audit

ROOT,OUT,WORK=audit.ROOT,audit.OUT,audit.WORK
ALL=np.setdiff1d(np.arange(35,96),np.arange(35,96,5))
JOINT=np.arange(25,101,5)
PREFIX=(5,10,20,40,80)
SAMPLERS={"train":29071,"dev":29072}
CHECK=audit.CHECK


def schedules(seed):
    rng=np.random.default_rng(88719+int(seed))
    cmds=np.vstack((rng.choice(ALL,size=40,replace=False),rng.choice(ALL,size=40,replace=False)))
    return cmds,rng.permutation(80)


def inputs(split):
    fixture,meta=audit.read(split)
    base,n,_=audit.SPLITS[split]
    receipt=json.loads((OUT/f"length_{split}.json").read_text())
    path=WORK/f"length_{split}.npz"
    assert receipt["path"]==audit.digest(path)
    assert receipt["simulator"]==meta["source"]
    assert receipt["source"]==audit.digest(ROOT/"scripts/evaluate/physical_fetch_length.py")
    assert receipt["protocol"]==audit.digest(OUT/"length.md")
    assert receipt["probes"]==n*240 and receipt["repeats"]==n*6
    with np.load(path,allow_pickle=False) as z:
        d=dict(z)
    assert all(np.isfinite(v).all() for v in d.values())
    CHECK(d["seed"],np.arange(base,base+n))
    CHECK(d["seed"],fixture["seed"])
    CHECK(JOINT/100,audit.DRIVE)
    for i,seed in enumerate(d["seed"]):
        commands,order=schedules(seed)
        CHECK(commands,d["commands"][i])
        CHECK(order,d["order"][i])
    assert d["commands"].shape==(n,2,40) and d["order"].shape==(n,80)
    assert d["motion"].shape==(n,2,3,40,26,2)
    assert d["violation"].shape==(n,2,3,40) and d["violation"].dtype==bool
    assert int(d["violation"].sum())==receipt["exits"]
    assert np.isin(d["commands"],ALL).all() and not np.intersect1d(JOINT,d["commands"]).size
    assert np.all(np.diff(np.sort(d["commands"],axis=-1),axis=-1)>0)
    assert np.all(np.sort(d["order"],axis=-1)==np.arange(80))
    return d,fixture


def packing(d):
    q=np.rint(d["motion"]*10_000).astype(np.int64)
    CHECK(q,np.rint(d["motion"]/.0001))
    rounded=q.astype(np.int16)
    CHECK(rounded,q)
    error=np.abs(rounded/10_000.-d["motion"])
    assert error.max()<=.0000500000001
    code=(d["commands"]+np.array([0,128])[None,:,None]).astype(np.uint8)
    CHECK(code&127,d["commands"])
    assert np.all((code>>7)==np.arange(2)[None,:,None])
    assert np.all(np.diff(np.sort(code.reshape(len(code),80),axis=-1),axis=1)>0)
    cost=rounded[0,0,0,0].nbytes+code.itemsize
    assert cost==105
    return dict(per_record_bytes=cost,pair_bytes=2*cost,minimum_tick=int(q.min()),maximum_tick=int(q.max()),
                max_rounding_error_mm=1000*error.max(),joint_amplitude_overlap=0,
                distinct_per_puck=40,available_hundredths=ALL.tolist(),
                between_puck_reuse=audit.summary([np.intersect1d(a,b).size for a,b in d["commands"]]))


def exposure(d):
    n=len(d["seed"])
    mask=d["violation"]
    order=d["order"]
    slots=np.argsort(order,axis=1).reshape(n,2,40)
    streams=np.zeros((n,3,3,80),bool)
    for row,seq in enumerate(order):
        for t,index in enumerate(seq):
            obj,k=divmod(int(index),40)
            if obj==0:
                streams[row,:,:,t]=mask[row,0,:,k][:,None]
            else:
                streams[row,:,:,t]=mask[row,1,:,k][None,:]
    reports={}
    last=0
    for length in PREFIX:
        physical=mask&(slots[:,:,None,:]<length)
        crossed=streams[...,:length]
        observed=crossed.any(-1)
        assert crossed.sum()==3*physical.sum()
        assert np.array_equal(observed,physical[:,0].any(-1)[:,:,None]|physical[:,1].any(-1)[:,None,:])
        assert int(observed.sum())>=last
        last=int(observed.sum())
        near=(order[:,:length]<40).sum(-1)
        only_one=(near==0)|(near==length)
        reports[str(length)]=dict(physical_trials=n*3*length,physical_exits=int(physical.sum()),
            streams=n*9,exposed_streams=last,affected_resets=int(observed.any((1,2)).sum()),
            max_exits_per_stream=int(crossed.sum(-1).max()),one_puck_only_resets=int(only_one.sum()),
            observations_first_puck=audit.summary(near))
    return reports


def wire_check(d):
    from scripts.aggregate_results import physical_fetch_length as policy
    n=len(d["seed"])
    inputs=policy.inputs(d)
    assert inputs.shape[:2]==(n*6,40)
    x=inputs.reshape(n,2,3,40,-1)
    CHECK(x[...,0],np.broadcast_to(d["commands"][:,:,None,:]/100,x.shape[:-1]))
    q=np.rint(d["motion"]*10000).astype(np.int16)
    CHECK(x[...,1:53].reshape(q.shape),q*.0001)
    ids=np.arange(n*2*3*40).reshape(n,2,3,40)
    labels=np.stack((ids,ids+1),-1)
    seq,tag=policy.combine(labels.reshape(-1,2),d)
    assert tag.dtype==np.uint8
    for row,order in enumerate(d["order"]):
        object_id,slot=np.divmod(order,40)
        expected=128*object_id+d["commands"][row,object_id,slot]
        for sibling in range(9):
            which=np.where(object_id==0,sibling//3,sibling%3)
            CHECK(tag[9*row+sibling],expected)
            CHECK(seq[9*row+sibling],labels[row,object_id,which,slot])
    # Synthetic per-record labels isolate the stream update from fitting the forest.
    values=np.random.default_rng(82702).normal(size=seq.shape)
    prior=np.array([-.9,.8])
    for length in PREFIX:
        part=values[:,:length]
        code=tag[:,:length]
        sums=np.zeros((len(code),2,2))
        counts=np.zeros((len(code),2),dtype=np.uint8)
        for t in range(length):
            idx=(np.arange(len(code)),(code[:,t]&128)>0)
            idx=idx[0],idx[1].astype(int)
            sums[idx]+=part[:,t]
            counts[idx]+=1
        m=np.where(counts[...,None]>0,sums/np.maximum(1,counts[...,None]),prior)
        CHECK(m.reshape(len(m),4),policy.summarize(part,code,prior))
        CHECK(m.reshape(len(m),4),policy.full_read(part,code,prior))
        assert sums.nbytes+counts.nbytes==34*len(m)
    return dict(ordered_records=int(tag.size),stream_prefix_cases=5*len(tag),
                source=audit.digest(policy.__file__),feature_dimensions=int(inputs.shape[-1]))


def replay(split,d,fixtures,e):
    rng=np.random.default_rng(SAMPLERS[split])
    starts=np.stack([fixtures["cal_history"][:,i,-1,3+3*i] for i in range(2)],1)
    recorded=d["motion"][...,0]+starts[:,:,None,None,None]
    x0=e.model.body("table0").pos[0]
    half=e.model.geom("table0").size[0]
    outside=(np.abs(recorded-x0)>half).any(-1)
    if (outside&~d["violation"]).any():
        raise ValueError("Unrecorded longitudinal exit")
    flagged=set(map(tuple,np.argwhere(outside|d["violation"]).tolist()))
    random_rows=set()
    for i,seed in enumerate(d["seed"]):
        obj=int(rng.integers(2))
        j=int(rng.integers(3))
        original=(int(seed)+3*obj+j)%40
        k=(original+int(rng.integers(1,40)))%40
        assert k!=original
        random_rows.add((i,obj,j,k))
    assert len(random_rows)==len(d["seed"])
    exits=[]
    replays=[]
    force=[]
    for i,obj,j,k in sorted(random_rows|flagged):
        seed=int(d["seed"][i])
        anchor,h=audit.fixture(e,seed,obj)
        CHECK(anchor,fixtures["cal_state"][i,obj])
        CHECK(h,fixtures["cal_history"][i,obj])
        inserted=np.array([[.10,2.],[.10,2.]])
        inserted[obj]=fixtures["profiles"][i,obj,j]
        code=int(d["commands"][i,obj,k])
        path,first,impulse,step_exit=audit.trajectory(e,anchor,code/100.,inserted,h[-1],True)
        columns=[3+3*obj,0]
        CHECK(path[:,columns]-h[-1,columns],d["motion"][i,obj,j,k])
        assert np.all(path[:,-1]>=0) and np.abs(path[:,-1]).sum()<=4.45+1.e-12
        which=2-obj
        assert first[which]>=0 and impulse[which]>0
        assert first[0]<0 and first[3-which]<0
        force.append(impulse[which])
        p=path[:,3:9].reshape(26,2,3)
        assert not audit.invalid(e,p[:,1-obj]).any()
        invalid=audit.invalid(e,p[:,obj]).any()
        assert invalid==d["violation"][i,obj,j,k]
        assert step_exit==invalid
        key=dict(seed=seed,puck=obj,profile=j,slot=k,hundredths=code)
        if invalid:
            exits.append(dict(**key,ordinal=int(np.flatnonzero(d["order"][i]==40*obj+k)[0])+1,
                              max_forward_excess_mm=1000*(p[:,obj,0].max()-x0-half),
                              lateral=bool((np.abs(p[:,obj,1]-e.model.body("table0").pos[1])>
                                            e.model.geom("table0").size[1]).any()),
                              low=bool((p[:,obj,2]<.39).any())))
        if (i,obj,j,k) in random_rows:
            replays.append(key)
    assert len(exits)==int(d["violation"].sum())
    return dict(random_seed=SAMPLERS[split],sample=len(random_rows),all_replayed=len(force),
                impulse_Ns=audit.summary(force),longitudinal_exits=int(outside.sum()),
                replayed_exits=exits,independent_sample=replays)


def check(split):
    e=audit.fork()
    try:
        d,b=inputs(split)
        pack=packing(d)
        visits=exposure(d)
        checked=replay(split,d,b,e)
        print(split,pack["between_puck_reuse"],checked["sample"],checked["all_replayed"])
        for k,item in visits.items():
            print(k,*[item[f] for f in ("physical_exits","exposed_streams","affected_resets","one_puck_only_resets")])
        report=dict(source=audit.digest(Path(__file__)),reconstruction=audit.digest(audit.__file__),
                    audit_plan=audit.digest(OUT/"length_audit_plan.md"),
                    study=audit.digest(OUT/f"length_{split}.json"),
                    joint=audit.digest(OUT/f"collision_{split}.json"),split=split,
                    resets=d["seed"].tolist(),packing=pack,prefixes=visits,replay=checked,
                    processing=wire_check(d))
        path=OUT/f"length_audit_{split}.json"
        if path.exists():
            assert json.loads(path.read_text())==report
        else:
            with path.open("x") as handle:
                json.dump(report,handle,indent=2,allow_nan=False)
        return report
    finally:
        e.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("train","dev","all"))
    split=parser.parse_args().split
    if split=="all":
        train,dev=check("train"),check("dev")
        assert set(train["resets"]).isdisjoint(dev["resets"])
    else:
        check(split)


if __name__=="__main__":
    main()
