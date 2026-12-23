"""Training-only precision goals with handoff between supply batches."""
from scripts.aggregate_results.fetch_pairing_order import *

def setup(split='manufacture',reps=24,seed=2517):
    a=load_motion('manufacture')
    b=load_motion(split)
    ca,cb,c,mean,std=encode(a,b,4)
    rng=np.random.default_rng(seed)
    n=len(cb)
    index=rng.random((n,reps,2,16)).argsort(-1)[...,:8]
    xx=np.take_along_axis(cb[:,None],index,3).reshape(-1,16)
    x=xx+16*np.arange(16)
    p=np.bincount((ca+16*np.arange(2)[None,:,None]).ravel(),minlength=32)/ca.size
    return a,b,ca,cb,c,mean,std,x,p,index

def targets(a,ds):
    assert not a['violation'].any() and a['contact'][...,0].all()
    return np.stack([np.abs(features(a,d)).max(-1)<=1 for d in ds],-1).astype(float)
def table(data,ds):
    a,b,ca,cb,c,mean,std,x,p,index=data
    ta=targets(a,ds)
    tb=targets(b,ds)
    q=tb[np.arange(len(b['seed']))[:,None,None,None],index[:,:,0,:,None],index[:,:,1,None,:]]
    y=q.reshape(len(x),64,-1)
    t=fitmap(ca,ta,c*2.)
    return t,y,ta
def first_stage(x,b):
    for j in range(8):
        assert np.array_equal(x[:,j]//16,np.full(len(x),j))
    mem=x[:,:2]
    for j in range(2,8):
        s=allpairs(np.column_stack([mem,x[:,j]]))
        k=b[j-2] if len(b)>1 else b[0]
        mem=s[np.arange(len(x)),k[s[:,:,0]%16,s[:,:,1]%16].argmax(1)]
    return mem

def collect(t,x,y,p):
    n=len(x)
    plans=forecast_many(t,p)
    col=np.arange(n)
    last=x[:,8:]
    h=t[:16,:16,0]
    def score(m):
        val=combine(m,t)
        return y[col,val[:,:,0].argmax(1),0]
    def ref(m):
        return retain(np.column_stack((m,last)),[u[...,0] for u in plans[6:]])
    def instant(m):
        return retain(np.column_stack((m,last)),[plans[-1][...,0]]*8)
    def pair(m):
        return retain(np.column_stack((m,last)),metric(t,h)*8)
    def first(z):
        m=x[:,:8]
        i=m[col,z[m%16].argmax(1)]
        j=last[col,h[i[:,None]%16,last%16].argmax(1)]
        return np.column_stack([i,j])
    u=h@p[16:]*2
    w=h.max(1)
    rms=((h*h)@p[16:]*2)**.5
    pairvalue=plans[5][:16,:16,0]
    mu=first_stage(x,[q[:16,:16,0] for q in plans[:6]])
    immediate=first_stage(x,[u[:,None]+u[None,:]])
    each=np.maximum(h[:,None,:],h[None,:,:])@(2*p[16:])
    cov=first_stage(x,[each])
    return {k:v for k,v in dict(
        ref=score(ref(mu)),full=score(x),recent=y.mean(1)[:,0],state=y.max(1)[:,0],
        now=score(instant(immediate)),coverage=score(instant(cov)),first=score(pair(immediate)),
        peak=score(first(w)),average=score(first(u)),second=score(first(rms)),
        peak2=score(instant(first_stage(x,[w[:,None]+w[None,:]]))),
        greedy=score(instant(first_stage(x,[pairvalue]))),
        oracle_first=score(instant(mu)),oracle_second=score(ref(immediate))
    ).items()}

def all_designs():
    for g in [.07,.10,.13,.16,.19,.22,.25,.28,.31]:
        for r in [.015,.025,.04,.055]:
            yield [('b',g,r)]
    yield from candidates()
def one(data,ds):
    t,y,ta=table(data,ds)
    x,p=data[-3:-1]
    out=[]
    for i,d in enumerate(ds):
        q=y[:,:,[i]]
        info=q.max(1).mean()-q.mean()
        if info<.20: continue
        v=t[:,:,[i]]
        r=collect(v,x,q,p)
        scores={k:z.mean() for k,z in r.items()}
        baseline=max(v for k,v in scores.items() if k not in ('full','state','ref','oracle_first','oracle_second','greedy'))
        scores['lead']=scores['ref']-baseline
        scores['margin']=scores['ref']-.7*scores['full']-.3*scores['recent']
        out.append([d,scores])
    return out
if __name__=='__main__':
    data=setup(reps=16)
    print('Loaded',flush=True)
    ds=list(all_designs())
    out=[]
    for i in range(0,len(ds),30):
        out.extend(one(data,ds[i:i+30]))
    with (OUT/'catalog_pilot.json').open('x') as f:
        json.dump(out,f,indent=2)
    for d,r in sorted([q for q in out if q[1]['margin']>0],key=lambda q:-q[1]['lead'])[:8]:
        print(d,{k:round(v*100,2) for k,v in r.items()})
