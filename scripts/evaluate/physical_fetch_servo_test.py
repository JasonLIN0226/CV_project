"""Freeze feedback on training fixtures, then run its physical FetchSlide test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from scripts.evaluate import physical_fetch_servo_fit as fit

S=fit.S
L=S.L
M=S.M
RULE=L.OUT/"servo_rule.json"
OUTPUT=L.OUT/"servo_results.json"
POLICY=None
COUNTS=(1,5,15,31,63,127,255)
ARMS=("feedback","coarse","suffix","fixture")


def archive(file,record):
    if file.exists():
        prior=json.loads(file.read_text())
        record=json.loads(json.dumps(record))
        for key in ("elapsed","inference_seconds"):
            if key in record:
                record[key] = prior[key]
        assert prior == record
    else:
        with file.open("x") as dst:
            json.dump(record,dst,allow_nan=False,indent=2)


def sources():
    return {str(Path(p).name):L.sha(p) for p in (Path(__file__),fit.__file__,S.__file__,M.__file__,
        S.P.__file__,L.__file__,L.OUT/"servo_protocol.md",L.OUT/"servo_pilot.json",L.OUT/"load_train.json")}


def train_data(tap):
    source=S.source("train")
    x=S.records(tap,range(23100,23196))
    x["stationary"]=source["history"][:,None].repeat(9,1)
    x["original"]=source["success"]
    return x


def train():
    start=perf_counter()
    pilot=json.loads((L.OUT/"servo_pilot.json").read_text())
    assert pilot["script"]==L.sha(fit.__file__) and pilot["collector"]==L.sha(S.__file__)
    tap=pilot["selected"]
    data=train_data(tap)
    ids=np.arange(96)
    folds=[(ids[ids%6!=j],ids[ids%6==j]) for j in range(6)]
    cv=fit.compare(data,folds,COUNTS)
    pre=fit.compare(dict(y=data["y"],recent=data["stationary"]),folds,COUNTS)
    choices={}
    for arm,opts,allowed in (("feedback",cv,fit.MODES),("coarse",cv,("coarse",)),("fixture",pre,("command_pose",))):
        keys=[(mode,k) for mode in allowed for k in COUNTS]
        choices[arm]=max(keys,key=lambda z:opts[z[0]+"_"+str(z[1])])
    files=[S.check(tap,i)[1] for i in range(23100,23196)]
    control=data["y"].mean((0,1)).argmax(0)
    result=dict(tap=tap,prefix=S.TAPS[tap],choices=choices,train_cv=cv,precommit_cv=pre,counts=COUNTS,
                suffix=control.tolist(),original=data["original"].mean((0,1)).argmax(0).tolist(),
                hashes=sources(),calibration=[x["bank"] for x in files],
                train_seeds=[x["seed"] for x in files],elapsed=perf_counter()-start,
                pilot_shots=pilot["shots"],new_training_shots=(96-9)*144,
                selected_tap_shots=96*144)
    archive(RULE,result)
    print("trained",tap,choices,cv["common"],max(cv.values()),flush=True)


def initialize():
    global POLICY
    rule=json.loads(RULE.read_text())
    assert rule["hashes"]==sources()
    data=train_data(rule["tap"])
    assert [S.check(rule["tap"],i)[1]["bank"] for i in range(23100,23196)]==rule["calibration"]
    POLICY=rule,data


def recommend(obs,arm):
    rule,data=POLICY
    if arm=="suffix":
        return np.asarray(rule["suffix"])
    mode,k=rule["choices"][arm]
    bank=data["stationary"] if arm=="fixture" else data["recent"]
    d=fit.neighbor_distance(bank,obs[None],mode)
    return fit.choose(data["y"],d,k)[0]


def closed_loop(e,row,j,tap,goal):
    choices={}
    n=S.TAPS[tap][1]
    schedules=[S.motion(tap,k) for k in range(16)]
    selected=None
    def feedback(t,history,default):
        nonlocal selected
        if t<n:
            return schedules[0][t]
        if t==n:
            observations=np.array([obs[:6] for obs in history[-4:]])
            start=perf_counter()
            choices["feedback"]=recommend(observations,"feedback")
            choices["elapsed"]=perf_counter()-start
            selected=int(choices["feedback"][goal])
            choices["coarse"]=recommend(observations,"coarse")
        return schedules[selected][t]
    S.P.track(e,row["recent"][j,3],row["mu"][j])
    x=L.shot(e,row["state"],0.,feedback=feedback)
    return x,choices,selected


def run(row):
    rule,_=POLICY
    seed=int(row["seed"])
    assert 23300<=seed<=23347
    tap=rule["tap"]
    v,n=S.TAPS[tap]
    initial=int(np.argmin(abs(L.SPEEDS-v)))
    e=L.env()
    e.reset(seed=0)
    pre= {k:recommend(row["history"],k) for k in ("fixture","suffix")}
    cases=[]
    for j,(track,delta) in enumerate(zip(row["mu"],row["insert"])):
        M.restore(e,row["state"],row["recent"][j],track,delta)
        target=(seed+j)%len(S.GOALS)
        actual,choice,k=closed_loop(e,row,j,tap,target)
        decision={**pre,**choice}
        M.restore(e,row["state"],row["recent"][j],track,delta)
        shots=[]
        for a in range(16):
            x=S.measure(e,row,j,S.motion(tap,a))
            np.testing.assert_array_equal(x["trace"][:n],row["trace"][j,initial,:n])
            if a==initial:
                np.testing.assert_array_equal(x["trace"],row["trace"][j,initial])
            shots.append(x)
        np.testing.assert_array_equal(actual["trace"],shots[k]["trace"])
        assert int(decision["feedback"][target])==k
        cases.append(dict(**L.stack(shots),**decision,replayed=k,verified_goal=target))
    return dict(seed=seed,**L.stack(cases))


def stat(x,boot):
    means=x.reshape(48,-1).mean(1)
    lo,hi=np.percentile(means[boot].mean(1),[2.5,97.5])
    return dict(mean=float(means.mean()),lo=float(lo),hi=float(hi),by_reset=means.tolist())


def evaluate(data,orig,rule):
    draws=np.random.default_rng(191223).integers(0,48,(20_000,48))
    success,metrics,ids={}, {}, {}
    for arm in (*ARMS,"original"):
        record=data if arm!="original" else orig
        chosen=data[arm] if arm!="original" else np.broadcast_to(rule["original"],(48,9,15))
        ids[arm]=chosen
        rows=np.arange(48)[:,None,None],np.arange(9)[None,:,None],chosen
        result=record["success"][(*rows,np.arange(15))]
        success[arm]=result.astype(float)*100
        commands=record["trace"][rows][...,-1]
        metrics[arm]=dict(success_pp=stat(success[arm],draws),
                          distance_mm=stat(1000*record["distance"][(*rows,np.arange(15))],draws),
                          effort=float(record["effort"][rows].mean()),
                          max_drive=float(commands.sum(-1).max()),
                          max_changes=int(np.sum(np.diff(commands,axis=-1)!=0,axis=-1).max()),
                          violations=int(np.sum(record["violation"][rows])),
                          command_disagreement=float(np.mean(chosen!=data["feedback"])),
                          goal_success_pp=success[arm].mean((0,1)).tolist())
    for arm,record in (("tap_ceiling",data),("constant_ceiling",orig)):
        success[arm]=record["success"].max(2).astype(float)*100
        metrics[arm]=dict(success_pp=stat(success[arm],draws))
    assert np.all(success["feedback"]<=success["tap_ceiling"])
    assert np.all(ids["fixture"]==ids["fixture"][:,:1])
    comparisons={f"{a}_minus_{b}":stat(success[a]-success[b],draws)
                 for a in ("feedback","coarse","suffix","tap_ceiling")
                 for b in ("coarse","suffix","fixture","original","constant_ceiling") if a!=b}
    return dict(metrics=metrics,paired_pp=comparisons,chosen={k:v.tolist() for k,v in ids.items()})


def development():
    start=perf_counter()
    rule=json.loads(RULE.read_text())
    assert rule["hashes"]==sources()
    orig=S.source("dev")
    filepath=S.WORK/"executions.npz"
    if filepath.exists():
        with np.load(filepath,allow_pickle=False) as saved:
            data={k:saved[k] for k in saved.files}
    else:
        entries=[dict(**S.subset(orig,i),history=orig["history"][i]) for i in range(48)]
        with ProcessPoolExecutor(max_workers=3,initializer=initialize) as pool:
            packets=[]
            for i,packet in enumerate(pool.map(run,entries),1):
                packets.append(packet)
                if i%6==0:
                    print(i,packet["seed"],round(perf_counter()-start,2),flush=True)
        data=L.stack(packets)
        assert all(np.isfinite(v).all() for v in data.values())
        with filepath.open("xb") as f:
            np.savez_compressed(f,**data)
    np.testing.assert_array_equal(data["seed"],orig["seed"])
    assert data["success"].shape==(48,9,16,15)
    assert np.array_equal(data["replayed"],np.take_along_axis(data["feedback"],data["verified_goal"][...,None],-1)[...,0])
    result=evaluate(data,orig,rule)
    result.update(rule=L.sha(RULE),data=L.sha(filepath),inputs=L.sha(L.OUT/"load_dev.json"),
                  elapsed=perf_counter()-start,inference_seconds=float(data["elapsed"].sum()),
                  shots=48*9*17,feedback_replays=48*9,bootstrap=191223,draws=20_000,
                  resets=data["seed"].tolist(),goals=S.GOALS.tolist())
    archive(OUTPUT,result)
    for k,row in result["metrics"].items():
        print(k,round(row["success_pp"]["mean"],3))
    for k,row in result["paired_pp"].items():
        print(k,*(round(row[q],3) for q in ("mean","lo","hi")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","dev"))
    args=p.parse_args()
    if args.stage=="train":
        train()
    else:
        development()
