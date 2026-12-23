"""Development choices for joint position and clearance. Uses training only in pilot mode."""
from scripts.aggregate_results.fetch_pairing_pilot import *

def load_motion(split):
    q=read(split)
    with np.load(WORK/f'{split}.npz') as f:
        trace=f['trace']
    q['p1']=trace[...,-1,3:6]-q['history'][:,None,None,-1,3:6]
    q['v']=trace[...,-1,6:9]-trace[...,-2,6:9]
    q['end']=trace[...,-1,6:9]-trace[...,-1,3:6]
    return q

def objectives(q):
    p=q['p1']
    d=q['delta']
    return dict(a=p[...,0],b=d[...,0],separation=np.linalg.norm(q['end'],axis=-1),
                shift=q['end'][...,0],lateral=abs(q['end'][...,1]),clear=np.abs(d[...,1]),
                spread=np.maximum(abs(p[...,1]),abs(d[...,1])),center=(p[...,0]+d[...,0])/2,
                speed=np.linalg.norm(q['v'],axis=-1)/.04)

def features(q,design):
    vals=objectives(q)
    return np.stack([(vals[nm]-g)/r for nm,g,r in design],-1)

def checks(a,b,enc,design,reps=48,full=False):
    ca,cb,c,mean,std=enc
    a1=features(a,design)
    b1=features(b,design)
    yt=(np.abs(a1).max(-1,keepdims=True)<=1.).astype(float)
    yd=(np.abs(b1).max(-1,keepdims=True)<=1.).astype(float)
    t=fitmap(ca,yt,c)
    x,y=episodes(cb,yd,reps,24891)
    prob=np.bincount((ca+32*np.arange(2)[None,:,None]).ravel(),minlength=64)/ca.size
    def score(pair):
        return decisions(forecast(pair,t),y).reshape(len(b['seed']),-1).mean(-1)
    res=dict(recent=yd.mean((1,2,3)),state=y.max(1).reshape(len(b['seed']),-1).mean(-1),
             full=score(x),reference=score(keep(x,value(t,prob))))
    def final(d):
        raw={k:v.mean() for k,v in d.items()}
        raw['margin']=raw['reference']-.7*raw['full']-.3*raw['recent']
        raw['history']=raw['full']-raw['recent']
        return raw
    r=final(res)
    if full or (r['history']>.13 and r['margin']>-.01):
        mean=fitmap(ca,a1,c)
        err=np.abs(a1).max(-1,keepdims=True)
        h=dict(mean=-np.abs(mean).max(-1),mse=-fitmap(ca,(a1**2).mean(-1,keepdims=True),c)[...,0],
               mae=-fitmap(ca,err,c)[...,0])
        for k,metric in h.items():
            res[k]=score(match(x,t,metric))
        for name,q in compressed(ca,yt,x,t,c).items():
            res[name]=decisions(q,y).reshape(len(b['seed']),-1).mean(1)
        best=max([k for k in res if k not in ['recent','state','full','reference']],key=lambda k:res[k].mean())
        res['lead']=res['reference']-res[best]
    if full:
        return res
    return final(res)

def designs():
    for g in [.055,.075,.095,.12,.145,.165]:
        for r in [.01,.02,.03]:
            for n in ('separation','shift'):
                yield [(n,g,r)]
    for g in [.08,.12,.17,.22,.28]:
        for p in [.20,.24,.28,.32,.36]:
            for r in [.03,.05,.075]:
                yield [('a',p,r),('b',g,r)]
    for n,r in [('separation',.02),('shift',.02),('spread',.015),('clear',.015),('lateral',.02),('speed',.04)]:
        for g in [.08,.13,.18,.23,.28]:
            for p in ([.06,.1,.14] if n in ['separation','shift'] else [0,.02,.04]):
                yield [('b',g,.05),(n,p,r)]
if __name__=='__main__':
    q=load_motion('train')
    a={k:v[:80] for k,v in q.items()}
    b={k:v[80:] for k,v in q.items()}
    enc=encode(a,b)
    result=[]
    for d in designs():
        r=checks(a,b,enc,d)
        result.append([d,r])
    with (OUT/'motion_pilot.json').open('x') as f:
        json.dump(result,f,indent=2)
    for d,r in sorted(result,key=lambda x:-x[1].get('lead',-2))[:7]:
        print(d,{k:round(v*100,1) for k,v in r.items()})
