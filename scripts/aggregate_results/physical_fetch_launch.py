"""F1 and the impossibility check for E3 on the FetchSlide launch bank."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/physical_fetch_20261213'
WORK=ROOT/'build/fetch_qualification'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(split):
    meta=json.loads((OUT/(split+'.json')).read_text())
    f=WORK/(split+'.npz')
    assert meta['protocol']==sha(OUT/'protocol.md') and meta['sha256']==sha(f)
    assert meta['script']==sha(ROOT/'scripts/evaluate/physical_fetch_launch.py')
    bank=dict(np.load(f))
    assert np.all(bank['recent']==bank['history'][:,None,-1])
    ok=(bank['distance']<.05)&~bank['violation'][...,None]
    assert np.all(ok==bank['success'])
    return bank


def info(x):
    s=x['success'].astype(float)
    oracle=s.max(2).mean(1)
    common=s.mean(1).max(1)
    ties=(s==s.max(2,keepdims=True)).all(1).any(1)
    assert np.all(ties==np.isclose(oracle,common))
    return common.mean(1),oracle.mean(1),1.-ties.mean(1)


def bins(x):
    return np.clip(np.floor(x['dx']/.05),0,15).astype(int)


def act(x, observed,ids):
    speed,reading=observed
    predictions=x['success'].reshape(-1,16,5)
    sample=bins(x).reshape(-1,16)
    count=len(ids)
    rows=[]
    for k,y,index in zip(speed,reading,ids):
        distance=np.sum((sample[:,k[index]]-y[index])**2,axis=1)
        w=np.exp(-1.3*(distance-distance.min()))
        rows.append((w @ predictions.reshape(len(w),-1)).reshape(16,5).argmax(0))
    return np.asarray(rows).reshape(count,5)


def run():
    a,b=load("train"),load("dev")
    assert not np.intersect1d(a['seed'],b['seed']).size
    common,oracle,change=info(b)
    n=len(b['seed'])
    speeds=np.repeat(b["sequence"][:,:8],6,axis=0)
    travel=np.take_along_axis(bins(b).reshape(-1,16),speeds,axis=1)
    all_idx=np.broadcast_to(np.arange(8),speeds.shape)
    rng=np.random.default_rng(18336)
    arm_ids={'full':all_idx, 'fifo':all_idx[:,-2:], 'first':all_idx[:,:2],
             'coverage':all_idx[:,[0,7]], 'random':np.argsort(rng.random(speeds.shape),1)[:,:2],
             'fastest':np.argsort(-speeds,axis=1)[:,:2], 'motion':np.argsort(-travel,axis=1,kind="stable")[:,:2]}
    decisions={k:act(a,(speeds,travel),ids) for k,ids in arm_ids.items()}
    decisions['recent']=np.tile(a['success'].mean((0,1)).argmax(0),(len(speeds),1))
    # Streaming ID stores two bytes. Quantize a running response standardized by speed.
    ref=bins(a).reshape(-1,16)
    center,scale=ref.mean(0),np.maximum(ref.std(0),.5)
    def code(s,r):
        acc=np.zeros(len(s),np.int16)
        for i,j in enumerate(s.T):
            inc=np.rint(50*(r[:,i]-center[j])*scale[j]).astype(int)
            acc=np.clip(acc.astype(int)+inc,-32768,32767).astype(np.int16)
        return acc.astype(float)
    test=code(speeds,travel)
    sims=np.array([code(np.tile(s,(len(ref),1)),ref[:,s]) for s in a["sequence"][:,:8]])
    # A random probe permutation is independent of physics. Marginalize it in the decoder.
    train_y=a['success'].reshape(-1,80).astype(float)
    train_x=sims.ravel()
    pred=[]
    for z in test:
        w=np.exp(-.5*((train_x-z)/65)**2).reshape(sims.shape).sum(0)
        pred.append((w @ train_y).reshape(16,5).argmax(0))
    decisions['streaming']=np.array(pred)
    scores={k:np.take_along_axis(b['success'].reshape(-1,16,5),p[:,None,:],axis=1).reshape(n,-1).mean(1)
            for k,p in decisions.items()}
    scores.update(best_common=common,ceiling=oracle,no_shared_optimum=change)
    scores.update(state_gain=oracle-common,history_gain=scores['full']-scores['recent'])
    for k in decisions:
        scores['headroom_'+k]=oracle-scores[k]
    ids=np.random.default_rng(191223).integers(0,n,(20_000,n))
    result={}
    for key,z in scores.items():
        ci=np.percentile(z[ids].mean(1),[2.5,97.5])
        result[key]=dict(mean=float(z.mean()),ci=ci.tolist(),families=z.tolist())
        print(key,round(100*z.mean(),2),np.round(ci*100,2))
    report=dict(scores=result,selected={k:x.tolist() for k,x in decisions.items()},source=sha(__file__),
                hashes={s:sha(OUT/(s+'.json')) for s in ['train','dev']})
    out=OUT/'screen.json'
    data=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if out.exists():
        assert out.read_text()==data
    else:
        with out.open('x') as f:
            f.write(data)


if __name__=='__main__':
    run()
