"""Training-only schedule pilot on four compatible lots of parts."""
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from sklearn.cluster import KMeans

from scripts.aggregate_results import fetch_pairing as F

OUT = F.ROOT/"runs/fetch_dispatch2_20261214"
NEAR = np.repeat(np.arange(8),2)
FAR = 8+2*(NEAR//2)+np.arange(16)%2
LOT = np.tile(np.repeat(np.arange(4),2),2)
SCHEDULES = dict(lots=[r for j in range(4) for r in [2*j,2*j+1,8+2*j,9+2*j]],
                 alternate=[r for i in range(8) for r in [i,i+8]],
                 pipeline=[0,1,2,3,8,9,4,5,10,11,6,7,12,13,14,15],
                 waves=list(range(16)))


def assign(q,code,reps,seed):
    rng=np.random.default_rng(seed)
    n=len(code)
    order=rng.random((n,reps,2,8)).argsort(-1)
    observations=np.take_along_axis(code[:,None],order,3).reshape(n*reps,16)
    x=(observations+16*np.arange(16)).astype(np.uint8)
    i=order[:,:,0,NEAR]
    j=order[:,:,1,FAR-8]
    targets=q[np.arange(n)[:,None,None],i,j].reshape(n*reps,16,-1)
    return x,targets


def forecast(x,m):
    status=np.full((len(x),16),16,int)
    status[np.arange(len(x))[:,None],x>>4]=x%16
    return m[status[:,NEAR],status[:,FAR]]


def terminal(m):
    assert m.shape[:2]==(17,17)
    tag=np.arange(256)
    addr=tag//16
    margin=np.where((addr<8)[:,None],m[tag%16,16],m[16,tag%16])
    single=np.maximum(margin,m[16,16])
    pair=np.maximum(single[:,None],single[None,:])
    left,right=np.nonzero((addr[:,None]<8)&(addr[None,:]>=8)&
                          (LOT[addr][:,None]==LOT[addr][None,:]))
    pair[left,right]=np.maximum(pair[left,right],m[left%16,right%16])
    pair[right,left]=pair[left,right]
    return pair.mean(-1)


def backup(v,code,schedule):
    p=np.stack([np.bincount(code[:,i].ravel(),minlength=16) for i in [0,1]],0)
    p=p/p.sum(1,keepdims=True)
    out=[v]
    for j in reversed(schedule[3:]):
        u=v[:,j*16:j*16+16]
        updated=np.zeros_like(v)
        for k,w in enumerate(p[j//8]):
            updated+=w*np.maximum(v,np.maximum(u[:,k,None],u[None,:,k]))
        v=updated
        out.append(v)
    return out[::-1]


def retain(x,values):
    mem=x[:,:2]
    for t,reading in enumerate(x[:,2:].T):
        choices=F.allpairs(np.column_stack((mem,reading)))
        estimates=values[t][choices[:,:,0],choices[:,:,1]]
        mem=choices[np.arange(len(x)),estimates.argmax(1)]
    assert mem.dtype==np.uint8 and mem.nbytes==2*len(x)
    return mem


def compression(a,y,m,centers,x):
    result={}
    for method in ("sensor","conditional","marginal"):
        enc=[]
        for k,table in enumerate([m,m.transpose(1,0,2)]):
            if method=="sensor":
                feat=centers
            elif method=="conditional":
                feat=table[:16,:16].reshape(16,-1)
            else:
                feat=table[:16,16]
            weights=np.bincount(a[:,k].ravel(),minlength=16)
            km=KMeans(2,random_state=17,n_init=10).fit(feat,sample_weight=weights)
            enc.append(km.labels_)
        coarse=np.stack([enc[k][a[:,k]] for k in [0,1]],1)
        pred=F.fitmap(coarse,y,10*np.eye(2))
        word=np.zeros(len(x),np.uint16)
        for token in x.T:
            bit=np.stack(enc)[token//128,token%16].astype(np.uint16)
            word|=bit<<(token//16).astype(np.uint16)
        status=(word[:,None]>>np.arange(16))&1
        result[method]=pred[status[:,NEAR],status[:,FAR]]
    return result


def panel(a,b,encoded,goals,radius,seed=72986,reps=128):
    ca,cb,centers=encoded[:3]
    fit=F.score_bank(a,goals,radius)
    test=F.score_bank(b,goals,radius)
    m=F.fitmap(ca,fit,centers)
    x,y=assign(test,cb,reps,seed)
    row=lambda outcomes: outcomes.reshape(len(cb),-1).mean(1)
    def score(mem):
        return row(F.decisions(forecast(mem,m),y))
    comp=compression(ca,fit,m,centers,x)
    raw=dict(state=row(y.max(1)),recent=test.mean((1,2,3)),full=score(x))
    raw.update({k:row(F.decisions(v,y)) for k,v in comp.items()})
    position=F.fitmap(ca,a["delta"],centers)
    goal=np.asarray(goals)[:,None]*np.array([1.,0.,0.])
    distance=np.linalg.norm(a["delta"][...,None,:]-goal,axis=-1)
    v=terminal(m)
    heur=dict(myopic=v,mean=terminal(-np.linalg.norm(position[...,None,:]-goal,axis=-1)),
              mse=terminal(-F.fitmap(ca,distance**2,centers)),
              mae=terminal(-F.fitmap(ca,distance,centers)))
    out=[]
    for name,schedule in SCHEDULES.items():
        z=x[:,schedule]
        values=backup(v,ca,schedule)
        r=dict(**raw,reference=score(retain(z,values)))
        r.update({k:score(retain(z,[u]*14)) for k,u in heur.items()})
        r.update(fifo=score(z[:,-2:]),first=score(z[:,:2]),coverage=score(z[:,[0,-1]]))
        top=max([k for k in r if k not in ("reference","state","full")],key=lambda k:r[k].mean())
        r["history"]=r["full"]-r["recent"]
        r["margin"]=r["reference"]-r["recent"]-.7*r["history"]
        r["lead"]=r["reference"]-r[top]
        out.append(dict(schedule=name,goals=goals,radius=radius,top=top,
                        summary={k:float(v.mean()) for k,v in r.items()},families={k:v.tolist() for k,v in r.items()}))
    return out


def train():
    bank=F.read("train")
    assert np.array_equal(bank["seed"],np.arange(71200,71328))
    return [{k:v[idx] for k,v in bank.items()} for idx in (slice(80),slice(80,None))]


def run():
    start=perf_counter()
    a,b=train()
    enc=F.encode(a,b,4)
    result=[]
    for goals,r in product([[.15],[.10],[.20],[.25],[.14,.16],[.1,.2]],[.02,.04]):
        experiment=panel(a,b,enc,goals,r)
        for e in experiment:
            print(e["goals"],r,e["schedule"],e["top"],[round(e["summary"][k]*100,1) for k in
                  ("recent","full","reference","myopic","lead","margin")],flush=True)
        result.extend(experiment)
    meta=dict(data=F.sha(F.OUT/"train.json"),protocol=F.sha(OUT/"pilot.md"),script=F.sha(__file__),
              base=F.sha(F.__file__),seconds=perf_counter()-start,results=result)
    with (OUT/"pilot.json").open("x") as f:
        json.dump(meta,f,allow_nan=False)


if __name__=="__main__":
    run()
