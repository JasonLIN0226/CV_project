"""Control for the calibration sensor and one-byte independent-station filtering."""
import json
from time import perf_counter
import numpy as np

from scripts.aggregate_results import physical_fetch_offset as O
from scripts.aggregate_results.physical_fetch_filter_belief import root_mass

T,C,S=O.T,O.C,O.S


def distances(bank,train):
    groups=len(bank["seed"])//2
    rng=np.random.default_rng((5051 if train else 6041)+2)
    family=np.arange(len(bank['seed'])).reshape(groups,1,2)
    siblings=np.concatenate([rng.random((groups,6,2)).argsort(1) for i in range(4)],axis=1)
    return bank["dx"][family,siblings][:,:,:,S.MENUS[2]].reshape(-1,16)


def inputs(a,b,train,t,quantile=True,tol=50):
    bank=a if train else b
    x,y,bins=O.data(bank,train,t)
    dx=distances(bank,train)
    assert np.array_equal(bins,np.floor(dx/.05).clip(0,15))
    if quantile:
        edges=np.quantile(a['dx'].reshape(-1,16)[:,S.MENUS[2]],np.arange(1,16)/16,axis=0)
        bins=(dx[:,None,:]>=np.tile(edges,(1,2))).sum(1)
        act=x//16
        x=(act*16+np.take_along_axis(bins,act,axis=1)).astype(np.uint8)
    if tol!=50:
        delta=dx[:,T.IDX,None]-dx[:,None,8+T.IDX]
        y=y&(abs(delta.reshape(-1,16,1)*1000-T.GOAL)<tol)
    return x,y,bins


class Calibrated(O.Conditional):
    def __init__(self,bank,quantile,tol):
        super().__init__(bank)
        dx=bank['dx'].reshape(-1,16)[:,S.MENUS[2]]
        if quantile:
            cuts=np.quantile(dx,np.arange(1,16)/16,axis=0)
            self.bins=(dx[:,None,:]>=cuts).sum(1)
        tok=np.arange(128)
        self.err=(self.bins[:,tok//16].T-tok[:,None]%16)**2
        self.center=np.array([np.median(dx[:,i][self.bins[:,i]==j])*1000 if (self.bins[:,i]==j).any()
                              else 50*j+25 for i in range(8) for j in range(16)])
        self.tol=tol

    def joint(self,a,b):
        c=np.pad(np.cumsum(b,axis=2),((0,0),(0,0),(1,0)))
        bins=np.arange(201)
        probs=[]
        for offset in T.GOAL//5:
            high=np.clip(bins-offset+self.tol//5,0,201)
            low=np.clip(bins-offset-self.tol//5+1,0,201)
            segment=c[:,:,high]-c[:,:,low]
            probs.append(np.einsum("nik,njk->nij",a,segment))
        return np.stack(probs,axis=-1).reshape(len(a),16,5)

    def predict(self,tokens):
        self.calls+=len(tokens)
        return np.concatenate([self.joint(*(self.marginal(tokens[i:i+256],k) for k in (0,1)))
                               for i in range(0,len(tokens),256)])


def local_filter(model,x,seed):
    err=model.err
    rng=np.random.default_rng(seed)
    anchors=np.zeros((256,len(model.bins)))
    anchors[1:129]=err
    for i in range(129,256):
        idx=rng.permutation(8)[:rng.integers(2,9)]
        z=model.bins[rng.integers(len(model.bins)),idx]
        anchors[i]=err[idx*16+z].sum(0)
    roots=root_mass(anchors)
    state=np.zeros((len(x),2),np.uint8)
    rows=np.arange(len(x))
    for trial in x.T:
        j=trial//128
        prior=state[rows,j]
        code,inv=np.unique(prior.astype(int)*128+trial%128,return_inverse=True)
        w=root_mass(anchors[code//128]+err[code%128])
        state[rows,j]=(w@roots.T).argmax(1)[inv]
    assert state.nbytes==len(x)*2
    hist=(roots**2@model.lookup.reshape(len(model.bins),-1)).reshape(256,4,201)
    return model.joint(hist[state[:,0]],hist[state[:,1]]).argmax(1)


def match(x,d):
    mem=x[:,:2]
    for token in x[:,2:].T:
        pool=np.column_stack([mem,token])[:,[[1,2],[0,2],[0,1]]]
        dist=d[pool%128]
        same=pool[:,:,0]//128==pool[:,:,1]//128
        cost=np.abs(dist[:,:,0]-dist[:,:,1])+1e4*same
        mem=pool[np.arange(len(x)),cost.argmin(1)]
    return mem


def evaluate(a,b,t,model,quantile):
    start=perf_counter()
    x,y,_=inputs(a,b,False,t,quantile,model.tol)
    n=len(x)
    d=model.center[x%128]
    speed=np.asarray(S.MENUS[2])[x//16%8]
    candidates=C.simple(x)
    candidates['fastest']=C.select_by(speed)
    candidates['motion']=C.select_by(d)
    candidates['contact']=C.select_by((d>50).astype(int))
    candidates['medium_fast']=C.select_by(-np.minimum(abs(speed-8),abs(speed-14)))
    candidates['central']=C.select_by(-abs(d-360))
    candidates['one_central']=O.one_each(x,abs(d-360))
    candidates['one_motion']=O.one_each(x,-d)
    candidates['one_first']=O.one_each(x,np.tile(np.arange(t),(len(x),1)))
    candidates['one_last']=O.one_each(x,-np.tile(np.arange(t),(len(x),1)))
    candidates['one_prior_median']=O.one_each(x,abs(d-np.median(a['dx'][:,:,S.MENUS[2]])*1000))
    for k in S.MENUS[2]:
        candidates[f'one_{k}']=O.one_each(x,abs(speed-k))
    candidates.update(full=np.tile(np.arange(t),(n,1)),recent=np.empty((n,0),int))
    p={k:model.predict(np.take_along_axis(x,idx,1)).argmax(1) for k,idx in candidates.items()}
    p['alignment']=model.predict(match(x,model.center)).argmax(1)
    for early,k in [(False,'causal'),(True,'hindsight')]:
        p[k]=C.reference(model,x,early)[0]
    p.update({f'stream_{s}':local_filter(model,x,s) for s in (17,29,43)})
    metrics={k:S.score(y,z) for k,z in p.items()}
    metrics['stream']=np.mean([metrics['stream_'+str(s)] for s in (17,29,43)],axis=0)
    eligible=[k for k in metrics if not k.startswith('stream_') and k not in ('full','causal','hindsight')]
    best=max(eligible,key=lambda k:metrics[k].mean())
    family=y.reshape(-1,24,16,5)
    metrics.update(best_common=family.mean(1).max(1).mean(1),ceiling=family.max(2).mean((1,2)),
                   reference_gap=metrics['causal']-metrics[best],history_gain=metrics['full']-metrics['recent'],
                   recovery_gap=metrics['causal']-.7*metrics['full']-.3*metrics['recent'])
    print(quantile,model.tol,t,best,[(k,round(metrics[k].mean()*100,2)) for k in
          ('full','recent',best,'causal','hindsight','stream','reference_gap','recovery_gap')],flush=True)
    return dict(best=best,records=t,quantile=quantile,tolerance=model.tol,metrics=C.summarize(metrics),
                decisions={k:v.tolist() for k,v in p.items()},seconds=perf_counter()-start)


if __name__=='__main__':
    a,b=(C.load('patches',k) for k in ('train','dev'))
    report={}
    for quantile in [True,False]:
        for tol in (50,25):
            model=Calibrated(a,quantile,tol)
            for t in (8,12,16):
                key=f'{quantile}_{tol}_{t}'
                item=evaluate(a,b,t,model,quantile)
                with (C.OUT/f'resolution_{key}.json').open('x') as f:
                    json.dump(dict(record=item,code=C.F.sha(__file__),protocol=C.F.sha(C.OUT/'resolution.md')),f,allow_nan=False)
