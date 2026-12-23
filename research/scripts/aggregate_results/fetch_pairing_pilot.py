"""Explore goals on the training split only."""
from scripts.aggregate_results.fetch_pairing import *

def match(x,t,score):
    m=x[:,:2]
    for time in range(2,x.shape[1]):
        p=allpairs(np.column_stack([m,x[:,time]]))
        rev=p[...,0]>p[...,1]
        i,j=np.minimum(p[...,0],p[...,1]),np.maximum(p[...,0],p[...,1])
        pair=(i<128)&(j>=128)
        pr=t[-1,:-1].mean(-1)
        ql=t[:-1,-1].mean(-1)
        prior=np.r_[ql,pr]
        marginal=prior[p%32+32*(p//128)].max(-1)
        sc=np.where(pair,score[i%32,j%32],marginal-100)
        m=p[np.arange(len(x)),sc.argmax(1)]
    return m

def metrics(a,ca,c,goals):
    dm=a['delta']
    v=fitmap(ca,dm,c)
    target=np.zeros((len(goals),3))
    target[:,0]=goals
    d=dm[...,None,:]-target
    mse=fitmap(ca,(d**2).sum(-1),c)
    mae=fitmap(ca,np.linalg.norm(d,axis=-1),c)
    err=v[...,None,:]-target
    return dict(mean=-np.linalg.norm(err,axis=-1).mean(-1),mse=-mse.mean(-1),mae=-mae.mean(-1))

def pilot(a,b,enc,goals,radius,reps=128):
    ca,cb,c,mean,std=enc
    yt=score_bank(a,goals,radius)
    yd=score_bank(b,goals,radius)
    t=fitmap(ca,yt,c)
    x,y=episodes(cb,yd,reps,24891)
    prob=np.bincount((ca+32*np.arange(2)[None,:,None]).ravel(),minlength=64)/ca.size
    results={}
    refs=keep(x,value(t,prob))
    def score(pair):
        return decisions(forecast(pair,t),y).mean()
    for k,u in metrics(a,ca,c,goals).items():
        results[k]=score(match(x,t,u))
    for name,q in compressed(ca,yt,x,t,c).items():
        results[name]=decisions(q,y).mean()
    controls=max(results.values())
    results.update(recent=yd.mean(),full=score(x),causal=score(refs),lead=score(refs)-controls)
    print(goals,radius,' '.join(f'{k} {100*v:.2f}' for k,v in results.items()),flush=True)
    return results
if __name__=='__main__':
    q=read('train')
    a={k:v[:80] for k,v in q.items()}
    b={k:v[80:] for k,v in q.items()}
    enc=encode(a,b)
    result={}
    for r in [.02,.03,.04,.05]:
        for g in [.10,.125,.15,.175,.2,.225,.25,.275]:
            result[f'{g}_{r}']=pilot(a,b,enc,[g],r,64)
    with (OUT/'pilot.json').open('x') as f:
        json.dump(result,f,indent=2)
