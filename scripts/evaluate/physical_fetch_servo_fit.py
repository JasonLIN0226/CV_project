"""Training-only choice of contact duration and suffix estimator."""
from pathlib import Path
import json

import numpy as np

from scripts.evaluate import physical_fetch_servo as S

L=S.L
MODES=("command_pose","response_xy","response_xyz","response_motion","coarse")


def features(x,mode):
    if x.shape[-2:]!=(4,6) or mode not in MODES:
        raise ValueError("Expected four observed positions only")
    x = x.reshape(-1,4,6)
    if mode=="coarse":
        x = np.rint(x*10_000)/10_000
    if mode=="command_pose":
        return x.reshape(len(x),-1)
    puck, arm = x[...,3:],x[...,:3]
    delta = np.diff(puck,axis=1)
    if mode in ("coarse","response_xy"):
        return np.c_[delta[...,:2].reshape(len(x),-1),puck[:,-1,:2]-arm[:,-1,:2]]
    if mode=="response_motion":
        return np.c_[delta[...,:2].reshape(len(x),-1)]
    return np.c_[delta.reshape(len(x),-1),puck[:,-1]-arm[:,-1],np.diff(arm,axis=1).reshape(len(x),-1)]


def neighbor_distance(x,z,mode):
    a,b = features(x,mode),features(z,mode)
    floor = 1.e-4 if mode=="coarse" else 1.e-6
    scale = np.maximum(a.std(0),floor)
    return np.sum(((b[:,None]-a[None])/scale)**2,-1)


def choose(y,d,k):
    targets = y.reshape(-1,16,len(S.GOALS)).astype(np.int32)
    threshold = np.partition(d,k-1,axis=1)[:,k-1,None]
    scores = (d<=threshold).astype(np.int32) @ targets.reshape(len(targets),-1)
    return scores.reshape(len(d),16,-1).argmax(1)


def achieved(y,ids):
    targets = y.reshape(-1,16,len(S.GOALS))
    return np.take_along_axis(targets,ids[:,None],axis=1)[:,0]


def compare(packet,folds,ks):
    x,y=packet["recent"],packet["y"]
    scores = {}
    for train,test in folds:
        def add(name,ids):
            scores.setdefault(name,[]).append(achieved(y[test],ids).reshape(len(test),-1).mean(1))
        add("common",np.repeat(y[train].mean((0,1)).argmax(0)[None],len(test)*9,0))
        for mode in MODES:
            d=neighbor_distance(x[train],x[test],mode)
            for k in ks:
                add(mode+"_"+str(k), choose(y[train],d,k))
    return {key:float(np.concatenate(vals).mean()) for key,vals in scores.items()}


def main():
    rows = []
    for tap,prefix in enumerate(S.TAPS):
        packet=S.records(tap,range(23100,23109))
        y = packet["y"]
        folds = [(np.delete(np.arange(9),i),np.array([i])) for i in range(9)]
        scores = compare(packet,folds,(1,5,15,31))
        best = max((k for k in scores if k!="common"),key=scores.get)
        entry = dict(tap=tap,prefix=prefix,cv=scores,best=best,
                     max_success=float(y.max(2).mean()),single_best=float(y.mean((0,1)).max(0).mean()),
                     violations=float(packet["violation"].mean()))
        print(tap,prefix,"common",round(scores["common"],4),"best",best,round(scores[best],4),
              "factual",round(entry["max_success"],4))
        rows.append(entry)
    selected = max(range(len(rows)), key=lambda i:rows[i]["cv"][rows[i]["best"]])
    train=S.source("train")
    y=train["success"][:9]
    record=dict(train_pilot=rows,selected=selected,initial_common=y.mean((0,1)).max(0).mean(),
                initial_max=y.max(2).mean(),script=L.sha(__file__),collector=L.sha(S.__file__),
                protocol=L.sha(L.OUT/"servo.md"),inputs=L.sha(L.OUT/"load_train.json"),shots=len(rows)*9*144)
    print("pilot selected",selected)
    dest=L.OUT/"servo_pilot.json"
    if dest.exists():
        assert json.loads(dest.read_text())==json.loads(json.dumps(record))
    else:
        with dest.open("x") as output:
            json.dump(record,output,allow_nan=False,indent=2)


if __name__=="__main__":
    main()
