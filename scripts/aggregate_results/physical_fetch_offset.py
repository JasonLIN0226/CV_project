"""Calibration-density study of the two-puck task. Training profiles only at write time."""
from itertools import combinations
from time import perf_counter
import json

import numpy as np

from scripts.aggregate_results import physical_fetch_tandem as T

C,S=T.C,T.S


class Conditional(T.Joint):
    def __init__(self,bank):
        super().__init__(bank,'offset')
        self.bins=C.F.bins(bank).reshape(-1,16)[:,S.MENUS[2]]

    def marginal(self,tokens,left):
        keys=[tuple(sorted((t[t//128==left]%128).tolist())) for t in tokens]
        for k in sorted(set(keys)-self.cache.keys()):
            err=self.err[list(k)].sum(0)
            rows=np.where(err==err.min())[0]
            hist=self.lookup[rows].mean(0)
            for val in k:
                which=np.flatnonzero(T.IDX==val//16)
                if len(which):
                    j=which[0]
                    valid=rows[self.bins[rows,val//16]==val%16]
                    if not len(valid):
                        valid=np.flatnonzero(self.bins[:,val//16]==val%16)
                    if len(valid):
                        hist[j]=self.lookup[valid,j].mean(0)
            self.cache[k]=hist
        return np.stack([self.cache[k] for k in keys])


def data(bank,train,t):
    x,y,bins=T.data(bank,train,'offset')
    groups=len(x)//24
    rng=np.random.default_rng((5051 if train else 6041)+2)
    for _ in range(4):
        rng.random((groups,6,2))
    order=rng.random((groups,16)).argsort(1)[:,:t].repeat(24,axis=0)
    mem=(order*16+np.take_along_axis(bins,order,axis=1)).astype(np.uint8)
    assert np.array_equal(mem[:,:8],x)
    return mem,y,bins


def one_each(x,cost):
    order=cost.argsort(1,kind='stable')
    i=order[:,0]
    rows=np.arange(len(x))
    other=x//128!=x[rows,i,None]//128
    j=np.where(other.any(1),np.where(other,cost,999).argmin(1),order[:,1])
    return np.stack([i,j],axis=1)


def run(train,dev,t,model,label):
    start=perf_counter()
    x,y,b=data(dev,False,t)
    n=len(y)
    ids=x//16
    speeds=np.asarray(S.MENUS[2])[ids%8]
    d=(x.astype(int)%16)*50+25
    candidates=C.simple(x)
    candidates['fastest']=C.select_by(speeds)
    candidates['slowest']=C.select_by(-speeds)
    candidates['medium_fast']=C.select_by(-np.minimum(abs(speeds-8),abs(speeds-14)))
    candidates['central']=C.select_by(-abs(d-360))
    candidates['one_central']=one_each(x,abs(d-360))
    candidates['one_prior_median']=one_each(x,abs(d-np.median(model.bins if hasattr(model,'bins') else C.F.bins(train)[:,:,S.MENUS[2]])*50-25))
    for speed in S.MENUS[2]:
        candidates[f'one_{speed}']=one_each(x,abs(speeds-speed))
    candidates['one_motion']=one_each(x,-d)
    candidates.update(full=np.tile(np.arange(t),(n,1)),recent=np.empty((n,0),int))
    action={}
    for name,index in candidates.items():
        action[name]=model.predict(np.take_along_axis(x,index,axis=1)).argmax(1)
    action['goal_coverage']=model.predict(S.cover(x)).argmax(1)
    for name,early in [('causal',False),('hindsight',True)]:
        action[name]=C.reference(model,x,early)[0]
    eligible=set(action)-{'causal','hindsight','full'}
    metrics={k:S.score(y,z) for k,z in action.items()}
    best=max(sorted(eligible),key=lambda k:metrics[k].mean())
    metrics.update(reference_gap=metrics['causal']-metrics[best],history_gain=metrics['full']-metrics['recent'],
                   recovery_gap=metrics['causal']-.7*metrics['full']-.3*metrics['recent'])
    preds=np.zeros((len(y),5))
    priv=np.zeros(len(y))
    for i,j in combinations(range(t),2):
        selected=model.predict(x[:,[i,j]]).argmax(1)
        values=np.take_along_axis(y,selected[:,None],axis=1)[:,0]
        priv=np.maximum(priv,values.mean(1))
    metrics['privileged_pair']=priv.reshape(-1,24).mean(1)
    print(label,t,best,[(k,round(metrics[k].mean()*100,2)) for k in
          ('full','recent',best,'causal','hindsight','privileged_pair','reference_gap','recovery_gap')],flush=True)
    return dict(model=label,records=t,best=best,metrics=C.summarize(metrics),actions={k:v.tolist() for k,v in action.items()},
                elapsed=perf_counter()-start)


if __name__=='__main__':
    a,b=(C.load('patches',k) for k in ('train','dev'))
    report={}
    for tag,model in [('conditional',Conditional(a)),('original',T.Joint(a,'offset'))]:
        for t in (8,12,16):
            report[f'{tag}_{t}']=run(a,b,t,model,tag)
    with (C.OUT/'offset_followup.json').open('x') as f:
        json.dump(dict(results=report,code=C.F.sha(__file__),protocol=C.F.sha(C.OUT/'offset_followup.md')),f,allow_nan=False)
