"""Joint command choices on independently executed, matched FetchSlide trajectories."""
import json
from itertools import combinations
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_stations as S
C=S.C
SPEED=np.array([6,8,11,13])
GOAL=np.arange(-120,121,60)
IDX=np.array([S.MENUS[2].index(i) for i in SPEED])


def data(bank,train,task):
    x,success,bins=S.compose(bank,2,train)
    groups=len(bank['seed'])//2
    rng=np.random.default_rng((5051 if train else 6041)+2)
    family=np.arange(len(bank['seed'])).reshape(groups,1,2)
    siblings=np.concatenate([rng.random((groups,6,2)).argsort(1) for _ in range(4)],axis=1)
    def part(v):
        return bank[v][family,siblings][:,:,:,SPEED].reshape(-1,2,4)
    travel=part("dx")
    valid=~part("violation")
    dist=travel[:,0,:,None]-travel[:,1,None,:]
    if task=='offset':
        y=(abs(dist[:,:,:,None]*1000-GOAL)<50)&(valid[:,0,:,None]&valid[:,1,None,:])[:,:,:,None]
    elif task=='double':
        y=success[:,IDX,None,:]&success[:,None,IDX+8,:]
    else:
        raise ValueError(task)
    return x,y.reshape(-1,16,5),bins


class Joint:
    def __init__(self,train,task):
        self.task=task
        self.y=np.empty((0,80))
        self.calls=0
        b=C.F.bins(train).reshape(-1,16)[:,S.MENUS[2]]
        i=np.arange(128)
        self.err=(b[:,i//16].T-i[:,None]%16)**2
        self.success=train['success'].reshape(-1,16,5)[:,SPEED].astype(float)
        dx=np.rint(train['dx'].reshape(-1,16)[:,SPEED]*200).astype(int).clip(0,200)
        valid=~train['violation'].reshape(-1,16)[:,SPEED]
        self.lookup=np.zeros((len(dx),4,201))
        self.lookup[np.arange(len(dx))[:,None],np.arange(4),dx]=valid
        self.cache={}

    def marginal(self,tokens,left):
        masks=tokens//128==left
        keys=[tuple(sorted((t[m]%128).tolist())) for t,m in zip(tokens,masks)]
        new=sorted(set(keys)-self.cache.keys())
        for start in range(0,len(new),512):
            part=new[start:start+512]
            loss=np.stack([self.err[list(k)].sum(0) for k in part])
            w=np.exp(-1.3*(loss-loss.min(1,keepdims=True)))
            w/=w.sum(1,keepdims=True)
            outcomes=self.success if self.task=='double' else self.lookup
            probs=(w @ outcomes.reshape(len(outcomes),-1)).reshape(len(part),4,-1)
            self.cache.update({k:v for k,v in zip(part,probs)})
        return np.stack([self.cache[k] for k in keys])

    def predict(self,tokens):
        self.calls+=len(tokens)
        output=[]
        for start in range(0,len(tokens),256):
            sub=tokens[start:start+256]
            a,b=(self.marginal(sub,k) for k in (0,1))
            if self.task=='double':
                y=a[:,:,None]*b[:,None,:]
            else:
                c=np.pad(np.cumsum(b,axis=2),((0,0),(0,0),(1,0)))
                bins=np.arange(201)
                probs=[]
                for offset in GOAL//5:
                    high=np.clip(bins-offset+10,0,201)
                    low=np.clip(bins-offset-9,0,201)
                    segment=c[:,:,high]-c[:,:,low]
                    probs.append(np.einsum("nik,njk->nij",a,segment))
                y=np.stack(probs,axis=-1)
            output.append(y.reshape(len(sub),16,5))
        return np.concatenate(output)


def balanced(x,priority):
    # Keep the top entry of each nonempty cell. Until both arrive keep the two best of the first.
    idx=x//16
    cost=priority[idx%8]
    order=np.argsort(cost,axis=1,kind='stable')
    i=order[:,0]
    rows=np.arange(len(x))
    other=idx//8!=idx[rows,i,None]//8
    j=np.where(other.any(1),np.where(other,cost,999).argmin(1),order[:,1])
    return np.stack([i,j],axis=1)


def screen(train,dev,task):
    started=perf_counter()
    x,y,bins=data(dev,False,task)
    n,t=x.shape
    a,b,_=data(train,True,task)
    model=Joint(train,task)
    arm=C.simple(x)
    speed=np.asarray(S.MENUS[2])[x//16%8]
    arm['fastest']=C.select_by(speed)
    arm['medium_fast']=C.select_by(-np.minimum(abs(speed-8),abs(speed-14)))
    arm['central']=C.select_by(-abs((x.astype(int)%16)*50+25-360))
    arm['full']=np.tile(np.arange(t),(n,1))
    arm['recent']=np.empty((n,0),int)
    grid=np.asarray(S.MENUS[2])
    ranks={'one_each_fastest':-grid,'one_each_middle':abs(grid-10)}
    for loc in grid:
        ranks[f'one_each_{loc}']=abs(grid-loc)
    for name,r in ranks.items():
        arm[name]=balanced(x,r)
    decisions={}
    for k,ids in arm.items():
        decisions[k]=model.predict(np.take_along_axis(x,ids,axis=1)).argmax(1)
    decisions['goal_coverage']=model.predict(S.cover(x)).argmax(1)
    for name,early in [('causal',False),('hindsight',True)]:
        decisions[name]=C.reference(model,x,early)[0]
    raw={k:S.score(y,v) for k,v in decisions.items()}
    family=y.reshape(-1,24,16,5)
    raw['ceiling']=family.max(2).mean((1,2))
    raw['best_common']=family.mean(1).max(1).mean(1)
    raw['no_shared_optimum']=1-(family==family.max(2,keepdims=True)).all(1).any(1).mean(1)
    idx=np.array(list(combinations(range(t),2)))
    actions=model.predict(x[:,idx].reshape(-1,2)).argmax(1).reshape(n,len(idx),5)
    oracle=np.take_along_axis(y,actions,axis=1).mean(2).max(1)
    raw['privileged_pair']=oracle.reshape(-1,24).mean(1)
    eligible=set(decisions)-{'full','causal','hindsight'}
    best=max(sorted(eligible),key=lambda k:raw[k].mean())
    raw.update(history_gain=raw['full']-raw['recent'],reference_gain=raw['causal']-raw['recent'],
               reference_gap=raw['causal']-raw[best],pair_bound=raw['privileged_pair']-raw[best])
    return dict(groups=n//24,seconds=perf_counter()-started,best=best,metrics=C.summarize(raw),
                decisions={k:v.tolist() for k,v in decisions.items()})


if __name__=='__main__':
    a,b=(C.load('patches',s) for s in ('train','dev'))
    results={}
    for key in ('double','offset'):
        r=results[key]=screen(a,b,key)
        print(key,r['best'],{k:round(float(x['mean'])*100,1) for k,x in r['metrics'].items()},flush=True)
    with (C.OUT/'tandem.json').open('x') as f:
        json.dump(dict(results=results,protocol=C.F.sha(C.OUT/'tandem.md'),source=C.F.sha(__file__)),f,allow_nan=False)
