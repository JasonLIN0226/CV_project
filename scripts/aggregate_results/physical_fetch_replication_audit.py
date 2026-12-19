"""Check integration snapshots, schedules, contacts and paired replication scores."""
import argparse
from pathlib import Path
import json

import numpy as np

from scripts.aggregate_results import physical_fetch_collision_audit as A
from scripts.aggregate_results import physical_fetch_length_audit as H

OUT,WORK=A.OUT,A.WORK
CHECK=A.CHECK
SEEDS=np.arange(26100,26148)


def read():
    proof=json.loads((OUT/"replicate_banks.json").read_text())
    files=[A.ROOT/f"scripts/evaluate/physical_fetch_{name}.py"
           for name in ("replicate","collision","length","launch")]
    assert proof["sources"]==[A.digest(p) for p in [*files,OUT/"replicate.md"]]
    prior=[]
    for split in ("train","dev"):
        path=WORK/f"collision_{split}.npz"
        receipt=json.loads((OUT/f"collision_audit_{split}.json").read_text())
        assert A.digest(path)==receipt["bank"]
        with np.load(path,allow_pickle=False) as old:
            prior.extend(old["seed"].tolist())
    assert len(prior)==len(set(prior))==144 and not set(prior).intersection(SEEDS)
    banks=[]
    for idx,name in enumerate(("collision","length")):
        file=WORK/f"replicate_{name}.npz"
        assert A.digest(file)==proof["banks"][idx]
        with np.load(file,allow_pickle=False) as z:
            banks.append(dict(z))
        CHECK(banks[-1]["seed"],SEEDS)
        assert all(np.isfinite(x).all() for x in banks[-1].values())
    joint,probes=banks
    assert joint["trace"].shape==(48,9,16,26,18) and joint["success"].shape==(48,9,16,5)
    assert probes["motion"].shape==(48,2,3,40,26,2) and probes["violation"].shape==(48,2,3,40)
    assert proof["seeds"]==[26100,26147] and proof["repeats"]==48*15
    assert proof["calibration"]==2304 and proof["joint"]==6912 and proof["long_probes"]==11520
    for i,seed in enumerate(SEEDS):
        profiles,order=A.draws(seed)
        CHECK(profiles,joint["profiles"][i])
        CHECK(order,joint["order"][i])
        commands,schedule=H.schedules(seed)
        CHECK(commands,probes["commands"][i])
        CHECK(schedule,probes["order"][i])
        CHECK(np.sort(schedule),np.arange(80))
        assert all(len(set(row))==40 for row in commands)
    assert np.intersect1d(H.JOINT,probes["commands"]).size==0
    return joint,probes,proof


def replay(e,joint,probes):
    rng=np.random.default_rng(29111)
    saved=[]
    for i,seed in enumerate(SEEDS):
        sibling=int(rng.integers(9))
        k=int((seed+3*sibling+rng.integers(1,16))%16)
        assert k!=(seed+3*sibling)%16
        s,h=A.fixture(e,seed)
        CHECK(s,joint["state"][i])
        CHECK(h,joint["history"][i])
        pair=joint["profiles"][i,[0,1],[sibling//3,sibling%3]]
        path,t,f,exit_joint=A.trajectory(e,s,A.DRIVE[k],pair,h[-1],True)
        CHECK(path,joint["trace"][i,sibling,k])
        CHECK(t>=0,joint["contacts"][i,sibling,k])
        assert exit_joint==joint["violation"][i,sibling,k]
        assert t[2]>=0 and t[1]<0 and f[2]>0
        if t[0]>=0:
            assert t[0]>t[2] and f[0]>0
        obj,p=map(int,rng.integers([2,3]))
        repeat=(int(seed)+3*obj+p)%40
        slot=(repeat+int(rng.integers(1,40)))%40
        assert slot!=repeat
        s,h=A.fixture(e,seed,obj)
        CHECK(s,joint["cal_state"][i,obj])
        CHECK(h,joint["cal_history"][i,obj])
        demand=np.array([[.1,2.],[.1,2.]])
        demand[obj]=joint["profiles"][i,obj,p]
        speed=probes["commands"][i,obj,slot]/100
        sample,u,w,exit_probe=A.trajectory(e,s,speed,demand,h[-1],True)
        fields=[3+3*obj,0]
        CHECK(sample[:,fields]-h[-1,fields],probes["motion"][i,obj,p,slot])
        assert exit_probe==probes["violation"][i,obj,p,slot]
        assert u[0]<0 and u[1+obj]<0 and u[2-obj]>=0 and w[2-obj]>0
        saved.append(dict(seed=int(seed),sibling=sibling,launch=k,impact=bool(t[0]>=0),
                          impulse=float(f[0]),puck=obj,profile=p,slot=slot,amplitude=float(speed)))
    return saved


def save(label,entry):
    record=dict(source=A.digest(__file__),protocol=A.digest(OUT/"replication_audit_plan.md"),
                receipt=A.digest(OUT/"replicate_banks.json"),**entry)
    path=OUT/f"replication_audit_{label}.json"
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(record))
    else:
        with path.open("x") as f:
            json.dump(record,f,allow_nan=False,indent=2)


def physical(joint,probes,receipt):
    e=A.fork()
    try:
        results=A.outcomes(e,joint)
        for tag,key in (("near","near_robot"),("far","far_robot"),("collisions","collision"),
                        ("joint_violations","violations"),("success_without_contact","successful_without_impact")):
            assert results[key]==receipt[tag]
        assert int(probes["violation"].sum())==receipt["probe_violations"]
        origin=np.stack([joint["cal_history"][:,j,-1,3+3*j] for j in range(2)],1)
        x=probes["motion"][...,0]+origin[:,:,None,None,None]
        half=e.model.geom("table0").size[0]
        clearance=half-np.abs(x-e.model.body("table0").pos[0])
        longitudinal=(clearance<0).any(-1)
        assert not (longitudinal&~probes["violation"]).any()
        details=replay(e,joint,probes)
        obs=H.exposure(probes)
        save("physical",dict(scene=A.digest(A.__file__),schedules=A.digest(H.__file__),
                            seed_range=[26100,26147],prior_overlap=0,original=results,
                            across_prefixes=obs,instrument=H.packing(probes),rng=29111,
                            minimum_longitudinal_clearance_mm=1000*clearance.min(),
                            long_probe_violations=int(probes["violation"].sum()),replays=details))
        print("joint,replayed impacts",len(details),sum(c["impact"] for c in details),
              "long replays",len(details),"calibration exits",results["calibration_violation"],receipt["probe_violations"],
              "first5 missing",obs["5"]["one_puck_only_resets"],"impacts",results["collision"])
    finally:
        e.close()


def statistics(joint):
    file=OUT/"replicate.json"
    report=json.loads(file.read_text())
    assert report["source"]==A.digest(A.ROOT/"scripts/aggregate_results/physical_fetch_replicate.py")
    assert report["protocol"]==A.digest(OUT/"replicate.md")
    labels=joint["success"]
    draws=np.random.default_rng(191223).choice(48,(20_000,48))
    weights=np.stack([(draws==i).sum(1) for i in range(48)],1)/48
    def verify(est,values):
        A.same(values,est["families"])
        A.same(values.mean(),est["mean"])
        A.same(np.quantile(weights@values,[.025,.975]),est["ci"])
    grouped={}
    checks=0
    previous=None
    for n in H.PREFIX:
        block=report["results"][str(n)]
        path=np.asarray(block["retained"])
        assert path.shape==(432,2) and (path>=0).all() and (path<n).all() and (path[:,1]>path[:,0]).all()
        if previous is not None:
            used,stop=previous
            assert np.all((path>=stop)|(path[:,:,None]==used[:,None]).any(-1))
        previous=path,n
        scores={}
        for arm,items in block["actions"].items():
            ids=np.array(items).reshape(48,9,5)
            assert ids.min()>=0 and ids.max()<16
            scores[arm]=labels[np.arange(48)[:,None,None],np.arange(9)[None,:,None],ids,np.arange(5)].mean((1,2))
        scores["noise"]=np.mean([scores[f"noise_{x}"] for x in (17,29,43)],0)
        scores["ceiling"]=labels.any(2).mean((1,2))
        scores["headroom"]=scores["ceiling"]-scores["likelihood"]
        scores["noise_delta"]=scores["noise"]-scores["likelihood"]
        for name,control in (("over_mean","mean34"),("over_pair","causal"),("over_fast","fast_pair"),
                             ("over_recent","recent")):
            scores[name]=scores["likelihood"]-scores[control]
        for name,x in scores.items():
            verify(block["metrics"][name],x)
            checks+=1
        grouped[n]=scores
    for name,item in report["change"].items():
        if name in grouped[80]:
            verify(item,grouped[80][name]-grouped[5][name])
            checks+=1
    endpoint=grouped[80]["headroom"]
    interval=np.quantile(weights@endpoint,[.025,.975])*100
    save("scores",dict(report=A.digest(file),interval_checks=checks,headroom_pp=100*endpoint.mean(),
                       paired_interval_pp=interval.tolist()))
    print("verified",checks,"headroom",round(100*endpoint.mean(),3),interval)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--scores",action="store_true")
    args=arg.parse_args()
    j,p,meta=read()
    if args.scores:
        statistics(j)
    else:
        physical(j,p,meta)
