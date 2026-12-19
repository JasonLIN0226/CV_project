"""Match the frozen calibration predictor across all bounded memory controls."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from scripts.aggregate_results import physical_fetch_launch as F


OUT=F.OUT


def load(which,split):
    if which=='constant':
        return F.load(split)
    prefix=f'patches_{split}'
    report=json.loads((OUT/f'{prefix}.json').read_text())
    f=F.WORK/(prefix+'.npz')
    assert report['sha256']==F.sha(f)
    assert report['source']==F.sha(F.ROOT/'scripts/evaluate/physical_fetch_patches.py')
    assert report['launcher']==F.sha(F.ROOT/'scripts/evaluate/physical_fetch_launch.py')
    assert report['protocol']==F.sha(OUT/'patches.md')
    x=dict(np.load(f))
    assert np.all(x['recent']==x['history'][:,None,-1])
    assert np.array_equal(x['success'],(x['distance']<.05)&~x['violation'][...,None])
    return x


def tokens(bank,order=None):
    if order is None:
        order=np.repeat(bank['sequence'][:,:8],6,axis=0)
    b=F.bins(bank).reshape(-1,16)
    return (order*16+np.take_along_axis(b,order,axis=1)).astype(np.uint8)


class Model:
    def __init__(self,x):
        b=F.bins(x).reshape(-1,16)
        num=np.arange(256)
        self.error=(b[:,num//16].T-num[:,None]%16)**2
        self.y=x['success'].reshape(len(b),-1).astype(float)
        self.calls=0

    def predict(self,tokens):
        outputs=[]
        self.calls+=len(tokens)
        for pos in range(0,len(tokens),512):
            error=self.error[tokens[pos:pos+512]].sum(1)
            w=np.exp(-1.3*(error-error.min(1,keepdims=True)))
            p=(w/w.sum(1,keepdims=True)) @ self.y
            outputs.append(p.reshape(len(w),16,-1))
        return np.concatenate(outputs)


def reference(model,x,early=False):
    g=model.y.shape[1]//16
    copies=g if early else 1
    h=x.repeat(copies,axis=0)
    mem=h[:,:2]
    row=np.arange(len(mem))
    for tok in h[:,2:].T:
        pool=np.column_stack([mem,tok])
        truth=model.predict(pool)
        choices=pool[:,[[1,2],[0,2],[0,1]]]
        picks=model.predict(choices.reshape(-1,2)).argmax(1).reshape(len(mem),3,g)
        rewards=np.take_along_axis(truth,picks,axis=1)
        utility=rewards[row,:,row%g] if early else rewards.mean(2)
        mem=choices[row,utility.argmax(1)]
    best=model.predict(mem).argmax(1)
    if early:
        best=best[row,row%g].reshape(-1,g)
    return best,mem


def select_by(key):
    return np.argsort(-key,axis=1,kind='stable')[:,:2]


def simple(x):
    s,y=x.astype(int)//16,x.astype(int)%16
    n,t=s.shape
    first=np.tile([0,1],(n,1))
    # Each replacement uses a fresh random coin. No episode-specific clock is stored.
    random=first.copy()
    rng=np.random.default_rng(191210)
    for k in range(2,t):
        draw=rng.integers(0,k+1,n)
        rows=np.flatnonzero(draw<2)
        random[rows,draw[rows]]=k
    return dict(fifo=first+t-2,first=first,coverage=first*[0,t-1],random=random,
                fastest=select_by(s),motion=select_by(y),contact=select_by((y>0).astype(int)),
                medium_fast=select_by(-np.minimum(abs(s-8),abs(s-14))))


def split_controls(train,dev):
    model=Model(train)
    x=tokens(dev)
    n,t=x.shape
    y=dev['success'].reshape(n,16,-1)
    result={}
    started=time.perf_counter()
    def add(k,p,stored,begin,calls):
        ok=np.take_along_axis(y,p[:,None],1)[:,0]
        result[k]=dict(decisions=p.tolist(),scores=ok.mean(1).reshape(-1,6).mean(1),
                       bytes=stored,seconds=time.perf_counter()-begin,calls_per_case=(model.calls-calls)/n)
    for k,i in {'recent':np.empty((n,0),int),'full':np.tile(np.arange(t),(n,1)),**simple(x)}.items():
        begin,calls=time.perf_counter(),model.calls
        mem=np.take_along_axis(x,i,axis=1)
        add(k,model.predict(mem).argmax(1),i.shape[1],begin,calls)
    for early in [False,True]:
        begin,calls=time.perf_counter(),model.calls
        k='hindsight' if early else 'causal'
        p,mem=reference(model,x,early)
        add(k,p,2,begin,calls)
        result[k]['mem']=mem.tolist()
    idx=np.asarray(list(combinations(range(t),2)))
    pair=model.predict(x[:,idx].reshape(-1,2)).argmax(1).reshape(n,len(idx),-1)
    outcomes=np.take_along_axis(y,pair,axis=1)
    ceiling=outcomes.mean(2).max(1).reshape(-1,6).mean(1)
    common,factual,changed=F.info(dev)
    scores={k:row.pop('scores') for k,row in result.items()}
    scores.update(best_common=common,ceiling=factual,no_shared_optimum=changed,
                  state_gain=factual-common,privileged_pair=ceiling)
    return result,scores,round(time.perf_counter()-started,4)


def summarize(raw):
    n=len(raw['recent'])
    samples=np.random.default_rng(191223).integers(0,n,(20_000,n))
    result={}
    for k,z in raw.items():
        z=np.asarray(z)
        result[k]=dict(mean=z.mean(),ci=np.percentile(z[samples].mean(1),[2.5,97.5]).tolist(),families=z.tolist())
    return result


def run(which):
    a,b=(load(which,k) for k in ('train','dev'))
    assert not np.intersect1d(a['seed'],b['seed']).size
    result,scores,seconds=split_controls(a,b)
    observed=F.bins(a).reshape(-1,16)
    center,scale=observed.mean(0),np.maximum(observed.std(0),.5)
    def code(s,r):
        acc=np.zeros(len(s),np.int16)
        for i,j in enumerate(s.T):
            acc=np.clip(acc.astype(int)+np.rint(50*(r[:,i]-center[j])*scale[j]),-32768,32767).astype(np.int16)
        return acc.astype(float)
    x=tokens(b).astype(int)
    sims=np.array([code(np.tile(s,(len(observed),1)),observed[:,s]) for s in a["sequence"][:,:8]])
    train_y=a['success'].reshape(-1,80).astype(float)
    begin=time.perf_counter()
    pred=[]
    for z in code(x//16,x%16):
        w=np.exp(-.5*((sims-z)/65)**2).sum(0)
        pred.append((w @ train_y).reshape(16,5).argmax(0))
    p=np.array(pred)
    result['streaming']=dict(decisions=p.tolist(),bytes=2,seconds=time.perf_counter()-begin,calls_per_case=1)
    scores['streaming']=np.take_along_axis(b['success'].reshape(len(x),16,-1),p[:,None],1).reshape(-1,30).mean(1)
    simple_keys=set(simple(x))|{'recent','streaming'}
    best=max(sorted(simple_keys),key=lambda k:scores[k].mean())
    scores.update(history_gain=scores['full']-scores['recent'],reference_gain=scores['causal']-scores['recent'],
                  reference_gap=scores['causal']-scores[best],pair_bound=scores['privileged_pair']-scores[best],
                  factual_bound=scores['ceiling']-scores[best])
    assert np.all(scores['causal']<=scores['privileged_pair']+1e-12)
    report=dict(data=which,source=F.sha(__file__),protocol=F.sha(OUT/'controls.md'),seconds=seconds,
                best_fixed_or_streaming=best,scores=summarize(scores),methods=result)
    out=OUT/f'{which}_controls.json'
    payload=json.dumps(report,allow_nan=False)+'\n'
    if not out.exists():
        with out.open('x') as f:
            f.write(payload)
    else:
        raise FileExistsError(out)
    print(which,best)
    for k,row in report['scores'].items():
        print(k,round(100*row['mean'],2),np.round(np.array(row['ci'])*100,2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which',choices=['constant','patches'])
    run(p.parse_args().which)
