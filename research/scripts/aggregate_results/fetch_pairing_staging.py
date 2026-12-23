"""Reach a pickup window at low speed. Training-only test of inspection order."""
from scripts.aggregate_results.fetch_pairing_rack import *

def order_input(x,mode):
    if mode=='shuffle': return x
    i=(x//128) if mode=='near' else (1-x//128)
    pos=np.argsort(i,kind='stable',axis=1)
    if mode=='alternating':
        pos=pos.reshape((-1,2,8)).transpose(0,2,1).reshape(-1,16)
    return np.take_along_axis(x,pos,1)

def policy_values(t,prob,mode):
    v=value(t,prob,3)[0]
    out=[v]
    for j in reversed(range(3,16)):
        p=prob.copy()
        if mode!='shuffle':
            r=(int(j>=8) if mode=='near' else int(j<8)) if mode!='alternating' else (1-j%2)
            p[np.arange(32)//16!=r]=0
            p/=p.sum()
        v=np.maximum(v[:,:,None],np.maximum(v[:,None,:],v[None,:,:])) @ p
        out.append(v)
    return out

def main_arms(t,p,mode):
    marginal=np.r_[t[:-1,-1,0],t[-1,:-1,0]]
    side=np.arange(32)//16
    combo=marginal[:,None]+marginal[None,:]
    return dict(ref=policy_values(t,p,mode),max_now=value(t,p,3),
                matching=metric(t,t[...,0]),utility=[combo],per_side=[combo+5*(side[:,None]!=side[None,:])])

def context(a,b,enc,design,reps,mode):
    ca,cb,c,mean,std=enc
    a1=features(a,design)
    b1=features(b,design)
    yt=(np.abs(a1).max(-1,keepdims=True)<=1.).astype(float)
    yd=(np.abs(b1).max(-1,keepdims=True)<=1.).astype(float)
    t=fitmap(ca,yt,c)
    x,y=rack(cb,yd,reps,24891)
    x=order_input(x,mode)
    prob=np.bincount((ca+16*np.arange(2)[None,:,None]).ravel(),minlength=32)/ca.size
    return t,x,y,prob,yt,yd,a1

def query(a,b,enc,design,mode,reps=16,complete=False):
    ca,cb,c,mean,std=enc
    t,x,y,p,yt,yd,a1=context(a,b,enc,design,reps,mode)
    def assess(q):
        return decisions(q,y).reshape(len(b['seed']),-1).mean(-1)
    def evaluate(pair):
        return assess(combine(pair,t))
    res=dict(recent=yd.mean((1,2,3)),state=y.max(1).reshape(len(b['seed']),-1).mean(-1),full=evaluate(x))
    arms=main_arms(t,p,mode)
    for nm,vs in arms.items():
        res[nm]=evaluate(act(x,vs))
    def lead():
        return (res['ref']-max([res[k] for k in res if k not in ('ref','state','full')],key=np.mean)).mean()
    if complete or lead()>.04:
        means=fitmap(ca,a1,c)
        err=np.abs(a1).max(-1,keepdims=True)
        h=dict(mean=-np.abs(means).max(-1),mse=-fitmap(ca,(a1**2).mean(-1,keepdims=True),c)[...,0],
               mae=-fitmap(ca,err,c)[...,0],violation=-fitmap(ca,np.maximum(err-1.,0.),c)[...,0])
        for k,s in h.items():
            res[k]=evaluate(act(x,metric(t,s)))
        for name,q in compressed_rack(ca,yt,x,t,c).items():
            res[name]=assess(q)
    l=lead()
    res['margin']=res['ref']-.7*res['full']-.3*res['recent']
    res['history']=res['full']-res['recent']
    if complete:
        return res
    return {k:v.mean() for k,v in res.items()}|{'lead':l}

def candidates():
    for g in [.10,.14,.18,.20,.23,.26,.30]:
        for r in [.03,.05,.07]:
            for v in [.02,.04,.06,.08,.12]:
                yield [('b',g,r),('speed',v/2,v/2)]
    yield from designs()
if __name__=='__main__':
    q=load_motion('train')
    a={k:v[:80] for k,v in q.items()}
    b={k:v[80:] for k,v in q.items()}
    enc=encode(a,b,bits=4)
    result=[]
    for d in candidates():
        for mode in ('near','far','alternating','shuffle'):
            r=query(a,b,enc,d,mode,reps=12)
            result.append([d,mode,r])
    with (OUT/'staging_pilot.json').open('x') as f:
        json.dump(result,f,indent=2)
    for d,mode,r in sorted(result,key=lambda x:-x[2].get('lead',-2))[:12]:
        print(d,mode,{k:round(v*100,1) for k,v in r.items()})
