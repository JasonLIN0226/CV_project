"""Multiple independent Fetch launch stations with one shared 16-action decision."""
from time import perf_counter
from itertools import combinations
import json
import numpy as np

from scripts.aggregate_results import physical_fetch_controls as C

D=np.arange(240,481,60)
MENUS={2:[4,6,8,10,11,12,13,14],4:[6,8,11,13],8:[7,11]}
OUT=C.OUT


def compose(bank,m,train):
    rng=np.random.default_rng((5051 if train else 6041)+m)
    groups=len(bank['seed'])//m
    family=np.arange(len(bank['seed'])).reshape(groups,1,m)
    siblings=np.concatenate([rng.random((groups,6,m)).argsort(1) for i in range(4)],axis=1)
    def gather(arr):
        v=arr[family,siblings][:,:,:,MENUS[m]]
        return v.reshape(groups*24,16,*v.shape[4:])
    bins=gather(C.F.bins(bank))
    y=gather(bank['success'])
    order=rng.random((groups,16)).argsort(1)[:,:8].repeat(24,axis=0)
    x=(order*16+np.take_along_axis(bins,order,axis=1)).astype(np.uint8)
    return x,y,bins


class Independent:
    def __init__(self,train,m):
        self.m=m
        menu=MENUS[m]
        self.size=len(menu)
        self.train=C.F.bins(train).reshape(-1,16)[:,menu]
        self.outcomes=train['success'].reshape(-1,16,5)[:,menu].astype(float)
        self.y=np.tile(self.outcomes,(1,m,1)).reshape(len(self.train),-1)
        self.calls=0

    def predict(self,mem):
        result=np.empty((len(mem),self.m,self.size,5))
        for i in range(self.m):
            labels=mem//16
            keep=(labels//self.size==i)
            result[:,i]=self.outcomes.mean(0)
            live=np.flatnonzero(keep.any(1))
            for offset in range(0,len(live),512):
                rows=live[offset:offset+512]
                loss=np.zeros((len(rows),len(self.train)))
                for j in range(mem.shape[1]):
                    diff=self.train[:,labels[rows,j]%self.size].T-(mem[rows,j,None]%16)
                    loss+=np.square(diff)*keep[rows,j,None]
                w=np.exp(-1.3*(loss-loss.min(1,keepdims=True)))
                result[rows,i]=((w/w.sum(1,keepdims=True))@self.outcomes.reshape(len(self.train),-1)).reshape(len(rows),self.size,5)
        self.calls+=len(mem)
        return result.reshape(len(mem),16,5)


def cover(tokens):
    mem=tokens[:,:2]
    for x in tokens[:,2:].T:
        options=np.column_stack((mem,x))[:,[[1,2],[0,2],[0,1]]]
        dist=np.abs((options[...,None]%16).astype(int)*50+25-D).min(2)
        utility=(dist<=50).sum(2)-dist.mean(2)/1000
        mem=options[np.arange(len(mem)),utility.argmax(1)]
    return mem


def direct(x,prior):
    targets=np.array([0,1,3,4])
    action=prior.argmax(0)[targets][None].repeat(len(x),axis=0)
    for tok in x.T:
        hit=np.abs((tok[:,None]%16).astype(int)*50+25-D[targets])<=25
        action=np.where(hit,tok[:,None]//16,action)
    p=action[:,[0,1,1,2,3]].copy()
    p[:,2]=prior[:,2].argmax()
    return p


def score(y,p):
    return np.take_along_axis(y,p[:,None,:],axis=1)[:,0].reshape(-1,24,5).mean((1,2))


def evaluate(m,train,dev):
    start=perf_counter()
    x,y,_=compose(dev,m,False)
    model=Independent(train,m)
    n,t=x.shape
    arm=C.simple(x)
    strength=np.asarray(MENUS[m])[x//16%model.size]
    arm['fastest']=C.select_by(strength)
    arm['medium_fast']=C.select_by(-np.minimum(abs(strength-8),abs(strength-14)))
    arm['central']=C.select_by(-abs((x.astype(int)%16)*50+25-360))
    arm['full']=np.tile(np.arange(t),(n,1))
    arm['recent']=np.empty((n,0),int)
    p={}
    for k,ids in arm.items():
        mem=np.take_along_axis(x,ids,axis=1)
        p[k]=model.predict(mem).argmax(1)
    p['coverage_goals']=model.predict(cover(x)).argmax(1)
    p['lookup']=direct(x,model.predict(x[:1,:0])[0])
    for name,early in [('causal',False),('hindsight',True)]:
        p[name]=C.reference(model,x,early)[0]
    raw={k:score(y,v) for k,v in p.items()}
    family=y.reshape(-1,24,16,5)
    raw['ceiling']=family.max(2).mean((1,2))
    raw['best_common']=family.mean(1).max(1).mean(1)
    raw['no_shared_optimum']=1-(family==family.max(2,keepdims=True)).all(1).any(1).mean(1)
    idx=np.array(list(combinations(range(t),2)))
    actions=model.predict(x[:,idx].reshape(-1,2)).argmax(1).reshape(n,len(idx),5)
    oracle=np.take_along_axis(y,actions,axis=1).mean(2).max(1)
    raw['privileged_pair']=oracle.reshape(-1,24).mean(1)
    eligible=set(p)-{'full','causal','hindsight'}
    best=max(sorted(eligible),key=lambda k:raw[k].mean())
    raw.update(history_gain=raw['full']-raw['recent'],reference_gain=raw['causal']-raw['recent'],
               reference_gap=raw['causal']-raw[best],pair_bound=raw['privileged_pair']-raw[best])
    return dict(cells=m,groups=n//24,seconds=perf_counter()-start,best=best,metrics=C.summarize(raw),
                decisions={k:v.tolist() for k,v in p.items()})


if __name__=='__main__':
    a,b=(C.load('patches',s) for s in ('train','dev'))
    results={}
    for m in MENUS:
        r=results[m]=evaluate(m,a,b)
        print(m,r['best'],{k:round(float(x['mean'])*100,1) for k,x in r['metrics'].items()},flush=True)
    with (OUT/'stations.json').open('x') as f:
        json.dump(dict(results=results,protocol=C.F.sha(OUT/'stations.md'),source=C.F.sha(__file__)),f,allow_nan=False)
