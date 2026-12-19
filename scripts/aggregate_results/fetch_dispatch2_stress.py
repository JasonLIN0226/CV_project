"""Challenge compatibility schedules using a packed action register and short planning."""
import json
from time import perf_counter
import numpy as np
from sklearn.cluster import KMeans
from scripts.aggregate_results import fetch_dispatch2 as A
F=A.F


def register(c,m,x,schedule,centers,kind):
    active=[]
    for j in range(8):
        end=max(schedule.index(8+(j//2)*2+k) for k in [0,1])
        active.append([schedule.index(j),end])
    capacity=max(sum(lo<=t<=hi for lo,hi in active) for t in range(16))
    bits=8//capacity
    assert bits in [1,2,4]
    if bits==4:
        code=np.arange(16)
    else:
        w=np.bincount(c[:,0].ravel(),minlength=16)
        features=centers if kind=="sensors" else m[:-1,:-1].reshape(16,-1)
        code=KMeans(n_clusters=1<<bits,n_init=10,random_state=17).fit(features,sample_weight=w).labels_
    weights=np.bincount(c[:,0].ravel(),minlength=16)
    table=np.stack([np.average(m[:-1,:-1].mean(-1)[code==i],axis=0,weights=weights[code==i])
                    for i in range(1<<bits)])
    slot=np.arange(8)%capacity
    for t in range(16):
        used=[slot[j] for j,(lo,hi) in enumerate(active) if lo<=t<=hi]
        assert len(set(used))==len(used)
    word=np.zeros(len(x),np.uint16)
    initial=True
    for a in schedule:
        symbol=x[:,a]&15
        if a<8:
            shift=int(slot[a])*bits
            mask=((1<<bits)-1)<<shift
            word=(word&np.uint16(65535-mask))|(code[symbol].astype(np.uint16)<<shift)
        else:
            for action in np.flatnonzero(A.FAR==a):
                key=A.NEAR[action]
                z=(word>>(int(slot[key])*bits))&((1<<bits)-1)
                value=np.rint(15*table[z,symbol]).astype(np.uint16)
                change=(value>(word>>12))|initial
                word[change]=(word[change]&255)|(value[change]<<12)|np.uint16(int(action)<<8)
                initial=False
        assert word.dtype==np.uint16 and word.nbytes==2*len(x)
    return ((word>>8)&15).astype(int)


def costs(q,goals,r,speed):
    if speed is None:
        return F.score_bank(q,goals,r)
    valid=q["contact"][...,0]&~q["violation"]
    return ((np.abs(q["delta"][...,0,None]-np.array(goals))<=r)&valid[...,None]&
            (q["speed"][...,None]<=speed)).astype(float)


def run_one(a,b,enc,goals,r,speed,reps=128):
    ca,cb,centers=enc[:3]
    train=costs(a,goals,r,speed)
    test=costs(b,goals,r,speed)
    x,y=A.assign(test,cb,reps,72986)
    m=F.fitmap(ca,train,centers)
    def aggregate(val):
        return val.reshape(len(cb),-1).mean(-1)
    def score(mem):
        return aggregate(F.decisions(A.forecast(mem,m),y))
    common=dict(state=aggregate(y.max(1)),recent=test.mean((1,2,3)),full=score(x))
    for tag,pred in A.compression(ca,train,m,centers,x).items():
        common[tag]=aggregate(F.decisions(pred,y))
    v=A.terminal(m)
    out=[]
    for label,schedule in A.SCHEDULES.items():
        ordered=x[:,schedule]
        plans=A.backup(v,ca,schedule)
        r0=dict(**common,reference=score(A.retain(ordered,plans)))
        for depth in [0,1,2]:
            plan=[]
            for t in range(2,16):
                plan.append(A.backup(v,ca,[0,0,0]+schedule[t+1:t+1+depth])[0])
            r0["look"+str(depth)]=score(A.retain(ordered,plan))
        for kind in ["sensors","success"]:
            pick=register(ca,m,x,schedule,centers,kind)
            r0["register_"+kind]=aggregate(y[np.arange(len(y)),pick])
        top=max((k for k in r0 if k not in ("state","reference","full","look2")),key=lambda k:r0[k].mean())
        r0["lead"]=r0["reference"]-r0[top]
        r0["history"]=r0["full"]-r0["recent"]
        r0["margin"]=r0["reference"]-r0["recent"]-.7*r0["history"]
        out.append(dict(schedule=label,goals=goals,radius=r,speed=speed,top=top,
                        summary={k:float(w.mean()) for k,w in r0.items()},
                        families={k:w.tolist() for k,w in r0.items()}))
    return out


def run():
    start=perf_counter()
    a,b=A.train()
    with np.load(F.WORK/"train.npz") as f:
        trace=f["trace"]
    speed=np.linalg.norm(trace[...,-1,6:9]-trace[...,-2,6:9],axis=-1)/.04
    a["speed"],b["speed"]=speed[:80],speed[80:]
    enc=F.encode(a,b,4)
    experiments=[([.15],.04,None),([.1],.04,None),([.14,.16],.04,None),([.15],.02,None)]
    experiments.extend(([g],.05,s) for g in [.18,.23] for s in [.04,.06,.08])
    out=[]
    for g,r,s in experiments:
        cases=run_one(a,b,enc,g,r,s)
        for c in cases:
            print(g,r,s,c["schedule"],c["top"],[round(100*c["summary"][k],1) for k in
                  ("recent","full","reference","register_success","look0","look1","look2","lead","margin")],flush=True)
        out.extend(cases)
    with (A.OUT/"stress.json").open("x") as f:
        json.dump(dict(results=out,script=F.sha(__file__),primary=F.sha(A.__file__),
                       plan=F.sha(A.OUT/"stress.md"),seconds=perf_counter()-start),f,allow_nan=False)


if __name__=="__main__":
    run()
