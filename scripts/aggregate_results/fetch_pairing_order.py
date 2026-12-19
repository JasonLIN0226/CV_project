"""A pickup request arrives between inspection batches. Pilot only on train fixtures."""
import numpy as np
from scripts.aggregate_results.fetch_pairing_panel import *
from scripts.aggregate_results.fetch_pairing_arrival import compose
def forecast_many(d,v):
    xx=np.stack([d[:16,16,:],d[16,:16,:]],0)
    r=xx.reshape(32,-1)
    x=np.maximum(np.maximum(r[:,None,:],r[None,:,:]),d[16,16])
    x[:16,16:]=np.maximum(x[:16,16:],d[:16,:16])
    x[16:,:16]=x[:16,16:].transpose(1,0,2)
    z=[x]
    for j in reversed(range(3,16)):
        if j==8: x=x.mean(-1,keepdims=True)
        i=16 if j>=8 else 0
        b=x[:,i:i+16]
        x=np.einsum('abkc,k->abc',np.maximum(x[:,:,None,:],np.maximum(b[:,None],b[None,:])),v[i:i+16]*2)
        z.append(x)
    return z[::-1]
def compressed_search(hh,x,yt,ca):
    code=[]
    for k in (0,1):
        r=hh if k==0 else hh.transpose(1,0,2)
        code.append(KMeans(2,n_init=4,random_state=17).fit(r[:16,:16].reshape(16,-1),sample_weight=np.bincount(ca[:,k].ravel(),minlength=16)).labels_)
    idx=np.stack(code)[x//128,x%16]
    coarse=np.stack([code[k][ca[:,k]] for k in (0,1)],axis=1)
    m=fitmap(coarse,yt,np.eye(2)*10)
    return m[idx[:,:8,None],idx[:,None,8:]].reshape(len(x),64,-1)
def retain(x,v):
    m=x[:,:2]
    for j in range(2,x.shape[1]):
        z=allpairs(np.column_stack((m,x[:,j])))
        i=levels(z)
        s=v[j-2][i[:,:,0],i[:,:,1]]
        m=z[np.arange(len(x)),s.argmax(1)]
    return m
def evaluate(t,x,y,p,yt,ca,minimum=False):
    n=len(x)
    g=t.shape[-1]
    plans=forecast_many(t,p)
    q=np.arange(n)
    def measured(z):
        return np.take_along_axis(y,z.argmax(1)[:,None],1)[:,0].mean()
    def resolve(v):
        start=retain(x[:,:8],[u[...,0] if u.ndim==3 else u for u in v[:6]])
        after=np.column_stack((start,x[:,8:]))
        out=[]
        for k in range(g):
            pair=retain(after,[u[...,k] for u in v[6:]])
            out.append(combine(pair,t)[...,k])
        return measured(np.stack(out,-1))
    r=dict(recent=y.mean(),state=y.max(1).mean(),full=measured(combine(x,t)),ref=resolve(plans))
    h=t[:16,:16]
    u=t[:16,16]
    optimistic=h.max(1)
    coverage=lambda v:np.maximum(v[:,None],v[None,:]).mean(-1)
    mean_pair=lambda v:v.mean(-1)[:,None]+v.mean(-1)[None,:]
    for metric,values in [('average',mean_pair(u)),('peak',mean_pair(optimistic)),('average_cover',coverage(u)),('peak_cover',coverage(optimistic)),('combined',coverage(h.reshape(16,-1))),('rms_cover',coverage(np.sqrt((h*h).mean(1))))]:
        before=np.zeros((32,32))
        before[:16,:16]=values
        r[metric]=resolve([before]*6+[plans[-1]]*8)
    def direct(key,score):
        pair=compose(x[:,:8],np.tile(coverage(score),(8,8)))
        actions=[]
        for k in range(g):
            s=score[pair%16,k]
            item=pair[q,s.argmax(1)]
            far=x[:,8:]
            part=far[q,h[(item%16)[:,None],far%16,k].argmax(1)]
            actions.append(combine(np.column_stack([item,part]),t)[...,k])
        r[key]=measured(np.stack(actions,-1))
    direct('first_mean',u)
    direct('first_peak',optimistic)
    direct('first_rms',np.sqrt((h*h).mean(1)))
    r['lead']=r['ref']-max(v for k,v in r.items() if k not in ('state','full','ref'))
    if minimum or r['lead']>.075:
        r['one_bit']=measured(compressed_search(t,x,yt,ca))
        r['lead']=min(r['lead'],r['ref']-r['one_bit'])
    r['margin']=r['ref']-r['recent']-.7*(r['full']-r['recent'])
    return r

def batch(a,b,enc,ds,reps=6):
    ca,cb,c=enc[:3]
    def outcomes(d):
        return np.stack([np.abs(features(d,design)).max(-1)<=1 for design in ds],-1).astype(float)
    ta=outcomes(a)
    tb=outcomes(b)
    t=fitmap(ca,ta,c)
    x,y=rack(cb,tb,reps,24891)
    x,y=relabel(order_input(x,'near'),y)
    p=np.bincount((ca+16*np.arange(2)[None,:,None]).ravel(),minlength=32)/ca.size
    return ca,t,x,y,p,ta
def requests():
    for a in [.2,.24,.28,.32,.36]:
        for b in [.08,.12,.17,.22,.28]:
            yield [('a',a,.05),('b',b,.05)]
    for b in [.12,.15,.18,.21,.24,.27]:
        for s in [.04,.08,.12]:
            yield [('b',b,.05),('speed',s/2,s/2)]

if __name__=='__main__':
    q=load_motion('train')
    a={k:v[:80] for k,v in q.items()}
    b={k:v[80:] for k,v in q.items()}
    enc=encode(a,b,bits=4)
    ds=list(requests())
    ca,t,x,y,p,ta=batch(a,b,enc,ds)
    result=[]
    keep=np.where((y.mean((0,1))>.05)&(y.max(1).mean(0)>.65))[0]
    for i,j in combinations(keep,2):
        r=evaluate(t[:,:,[i,j]],x,y[:,:,[i,j]],p,ta[...,[i,j]],ca)
        result.append([[ds[i],ds[j]],r])
    with (OUT/'order_pilot.json').open('x') as f:
        json.dump(result,f,indent=2)
    for ds,r in sorted([r for r in result if r[1]['margin']>0],key=lambda q:-q[1]['lead'])[:4]:
        print(ds,{k:round(v*100,2) for k,v in r.items()})
