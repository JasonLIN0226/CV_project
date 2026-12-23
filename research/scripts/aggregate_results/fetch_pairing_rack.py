"""Scale the actual inventory to the entire rack and preserve the two-byte limit."""
from scripts.aggregate_results.fetch_pairing_motion import *
from time import perf_counter
from sklearn.cluster import KMeans

def levels(x):
    return x%16+16*(x//128)
def combine(x,m):
    idx=np.full((len(x),16),16,int)
    idx[np.arange(len(x))[:,None],x//16]=x%16
    return m[idx[:,:8,None],idx[:,None,8:]].reshape(len(x),64,-1)

def rack(c,y,reps,seed):
    n=len(c)
    rng=np.random.default_rng(seed)
    ids=np.argsort(rng.random((n,reps,2,8)),axis=-1)
    rows=np.arange(n)[:,None,None]
    z=np.concatenate([c[rows,k,ids[:,:,k]] for k in range(2)],-1)
    t=y[rows[...,None],ids[:,:,0,:,None],ids[:,:,1,None,:]]
    order=rng.random((n,reps,16)).argsort(-1)
    x=np.take_along_axis(z+np.arange(16)*16,order,axis=-1)
    return x.reshape(-1,16),t.reshape(n*reps,64,-1)

def act(x,v):
    m=x[:,:2]
    for time in range(2,x.shape[1]):
        pool=np.column_stack((m,x[:,time]))
        z=allpairs(pool)
        ids=levels(z)
        val=v[min(len(v)-1,x.shape[1]-time-1)][ids[:,:,0],ids[:,:,1]]
        m=z[np.arange(len(x)),val.argmax(1)]
    return m

def metric(t,s):
    g=t.mean(-1)
    score=np.zeros((32,32))
    margin=np.r_[g[:-1,-1],g[-1,:-1]]
    score[:]=np.maximum(margin[:,None],margin[None,:])-1e5
    score[:16,16:]=s[:16,:16]
    score[16:,:16]=s[:16,:16].T
    return [score]

def compressed_rack(train_c,train_y,x,t,centers):
    result={}
    for method in ['sensors','success','distribution']:
        code=[]
        for k in (0,1):
            response=t[:-1,:-1] if k==0 else t[:-1,:-1].transpose(1,0,2)
            feature=centers if method=='sensors' else response.reshape(16,-1)
            if method=='distribution':
                feature=response.mean(1)
            freq=np.bincount(train_c[:,k].ravel(),minlength=16)
            code.append(KMeans(2,n_init=10,random_state=17).fit(feature,sample_weight=freq).labels_)
        coarse=np.stack([code[k][train_c[:,k]] for k in (0,1)],axis=1)
        m=fitmap(coarse,train_y,np.eye(2)*10)
        idx=np.zeros((len(x),16),int)
        idx[np.arange(len(x))[:,None],x//16]=np.stack(code)[x//128,x%16]
        result[method]=m[idx[:,:8,None],idx[:,None,8:]].reshape(len(x),64,-1)
    return result

def check(a,b,enc,design,reps=8,extended=False):
    ca,cb,c,mean,std=enc
    a1=features(a,design)
    b1=features(b,design)
    yt=(np.abs(a1).max(-1,keepdims=True)<=1.).astype(float)
    yd=(np.abs(b1).max(-1,keepdims=True)<=1.).astype(float)
    t=fitmap(ca,yt,c)
    x,y=rack(cb,yd,reps,24891)
    prob=np.bincount((ca+16*np.arange(2)[None,:,None]).ravel(),minlength=32)/ca.size
    def evaluate(z):
        return decisions(z,y).reshape(len(b['seed']),-1).mean(-1)
    def score(v):
        return evaluate(combine(act(x,v),t))
    res=dict(recent=yd.mean((1,2,3)),state=y.max(1).reshape(len(b['seed']),-1).mean(-1),
             full=evaluate(combine(x,t)),reference=score(value(t,prob,16)))
    means=fitmap(ca,a1,c)
    err=np.abs(a1).max(-1,keepdims=True)
    h=dict(mean=-np.abs(means).max(-1),mse=-fitmap(ca,(a1**2).mean(-1,keepdims=True),c)[...,0],
           mae=-fitmap(ca,err,c)[...,0])
    for k,s in h.items():
        res[k]=score(metric(t,s))
    if extended or min((res['reference']-res[k]).mean() for k in h)>.04:
        for name,q in compressed_rack(ca,yt,x,t,c).items():
            res[name]=evaluate(q)
    best=max([k for k in res if k not in ['recent','state','full','reference']],key=lambda k:res[k].mean())
    res['lead']=res['reference']-res[best]
    res['margin']=res['reference']-.7*res['full']-.3*res['recent']
    res['history']=res['full']-res['recent']
    res['myopic']=score(metric(t,t.mean(-1)))
    return res if extended else {k:v.mean() for k,v in res.items()}

if __name__=='__main__':
    q=load_motion('train')
    a={k:v[:80] for k,v in q.items()}
    b={k:v[80:] for k,v in q.items()}
    enc=encode(a,b,bits=4)
    result=[]
    for d in designs():
        r=check(a,b,enc,d)
        result.append([d,r])
    with (OUT/'rack_pilot.json').open('x') as f:
        json.dump(result,f,indent=2)
    for d,r in sorted(result,key=lambda x:-x[1].get('lead',-2))[:7]:
        print(d,{k:round(v*100,1) for k,v in r.items()})
