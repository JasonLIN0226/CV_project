"""Held-family physical screen using observable solo responses and joint delivery."""
from pathlib import Path
from itertools import combinations
import json,hashlib,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'build/fetch_pairing'
OUT=ROOT/'runs/fetch_pairing_20261214'
KEYS=np.arange(8,dtype=int)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(split):
    file=WORK/f'{split}.npz'
    receipt=json.loads((OUT/f'{split}.json').read_text())
    assert sha(file)==receipt['sha256']
    with np.load(file) as f:
        return {k:f[k] for k in ['seed','history','contact','delta','violation','probe_impulse','probe_delta','probe_exit']}

def obs(b):
    return np.log(np.maximum(.001,np.stack([b['probe_delta'][...,0],b['probe_impulse'][...,0]],-1)))

def encode(a,b,bits=5):
    from sklearn.cluster import KMeans
    x=obs(a)
    mean=x.mean((0,1,2))
    std=x.std((0,1,2))
    scale=lambda y:(obs(y)-mean)/std
    km=KMeans(2**bits,n_init=10,random_state=17).fit(scale(a).reshape(-1,2))
    def ef(bank):
        return km.predict(scale(bank).reshape(-1,2)).reshape(obs(bank).shape[:-1])
    return ef(a),ef(b),km.cluster_centers_,mean,std

def score_bank(b,goals,radius):
    valid=b['contact'][...,0]&~b['violation']
    d=np.linalg.norm(b['delta'][...,None,:]-np.array(goals)[:,None]*[1.,0.,0.],axis=-1)
    return ((d<radius)&valid[...,None]).astype(float)

def fitmap(tokens,target,c):
    m=len(c)
    ix=(m*tokens[:,0,:,None]+tokens[:,1,None,:]).reshape(-1)
    count=np.bincount(ix,minlength=m*m).reshape(m,m)
    y=target.reshape(len(ix),-1)
    total=np.stack([np.bincount(ix,weights=r,minlength=m*m) for r in y.T],-1).reshape(m,m,-1)
    d2=((c[:,None]-c[None,:])**2).sum(-1)
    kernel=np.exp(-d2/(2*.34**2))
    def smooth(t):
        return np.einsum('ij,jkg,lk->ilg',kernel,t,kernel,optimize=True)
    sums=np.zeros((m+1,m+1,y.shape[1]))
    num,den=smooth(total),smooth(count[...,None])
    sums[:m,:m]=np.divide(num,den,out=np.broadcast_to(y.mean(0),num.shape).copy(),where=den>0)
    sums[m,:m]=np.einsum('ijg,i->jg',sums[:m,:m],count.sum(1)/len(y))
    sums[:m,m]=np.einsum('ijg,j->ig',sums[:m,:m],count.sum(0)/len(y))
    sums[m,m]=y.mean(0)
    return sums

def episodes(c,y,reps,seed):
    n=len(c)
    rng=np.random.default_rng(seed)
    ids=np.argsort(rng.random((n,reps,2,8)),axis=-1)[...,:4]
    rows=np.arange(n)[:,None,None]
    z=np.concatenate([c[rows,k,ids[:,:,k]] for k in range(2)],-1)
    t=y[rows[...,None],ids[:,:,0,:,None],ids[:,:,1,None,:]]
    order=rng.random((n,reps,8)).argsort(-1)
    x=np.take_along_axis(z+KEYS*32,order,axis=-1)
    return x.reshape(-1,8),t.reshape(n*reps,16,-1)

def forecast(x,M):
    idx=np.full((len(x),8),len(M)-1,dtype=int)
    idx[np.arange(len(x))[:,None],x//32]=x%32
    return M[idx[:,:4,None],idx[:,None,4:]].reshape(len(x),16,-1)

def decisions(q,y):
    return np.take_along_axis(y,q.argmax(1)[:,None,:],1)[:,0]

def value(t,probs,steps=8):
    m=len(t)-1
    g=t.mean(-1)
    v=np.zeros((2*m,2*m))
    marginal=np.r_[g[:m,m],g[m,:m]]
    v[:m,m:]=g[:m,:m]
    v[m:,:m]=g[:m,:m].T
    v=np.maximum(np.maximum(marginal[:,None],marginal[None,:]),np.maximum(v,g[m,m]))
    out=[v]
    for _ in range(steps-3):
        v=np.maximum(v[:,:,None],np.maximum(v[:,None,:],v[None,:,:])) @ probs
        out.append(v)
    return out

def keep(x,values):
    m=x[:,:2]
    for time in range(2,x.shape[1]):
        pool=np.column_stack((m,x[:,time]))
        z=allpairs(pool)
        ids=z%32 + 32*(z//128)
        val=values[min(len(values)-1,x.shape[1]-time-1)][ids[:,:,0],ids[:,:,1]]
        m=z[np.arange(len(x)),val.argmax(1)]
    return m

def allpairs(pool):
    return pool[:,[[1,2],[0,2],[0,1]]]

def compressed(train_c,train_y,x,t,centers):
    from sklearn.cluster import KMeans
    result={}
    for method in ['sensors','success','distribution']:
        code=[]
        for k in (0,1):
            response=t[:-1,:-1] if k==0 else t[:-1,:-1].transpose(1,0,2)
            feature=centers if method=='sensors' else response.reshape(32,-1)
            if method=='distribution':
                feature=response.mean(1)
            freq=np.bincount(train_c[:,k].ravel(),minlength=32)
            code.append(KMeans(4,n_init=10,random_state=17).fit(feature,sample_weight=freq).labels_)
        coarse=np.stack([code[k][train_c[:,k]] for k in (0,1)],axis=1)
        m=fitmap(coarse,train_y,np.eye(4)*10)
        idx=np.zeros((len(x),8),int)
        idx[np.arange(len(x))[:,None],x//32]=np.stack(code)[x//128,x%32]
        result[method]=m[idx[:,:4,None],idx[:,None,4:]].reshape(len(x),16,-1)
    return result

def paired(v):
    r=np.random.default_rng(191223).integers(len(v),size=(20000,len(v)))
    return [v.mean().item(),*np.quantile(v[r].mean(1),[.025,.975]).tolist()]

def screen(a,b,enc,goals,radius,reps=128):
    ca,cb,c,mean,std=enc
    yt=score_bank(a,goals,radius)
    yd=score_bank(b,goals,radius)
    t=fitmap(ca,yt,c)
    x,y=episodes(cb,yd,reps,24891)
    prob=np.bincount((ca+32*np.arange(2)[None,:,None]).ravel(),minlength=64)/ca.size
    raw={}
    def add(name,v):
        raw[name]=v.reshape(len(b['seed']),-1).mean(1)
    add('recent',yd)
    add('state',y.max(1))
    add('full',decisions(forecast(x,t),y))
    add('first',decisions(forecast(x[:,:2],t),y))
    add('fifo',decisions(forecast(x[:,-2:],t),y))
    add('coverage',decisions(forecast(x[:,[0,-1]],t),y))
    for k,m in compressed(ca,yt,x,t,c).items():
        add('compressed_'+k,decisions(m,y))
    for k,d in [('reference',8),('myopic',3)]:
        pair=keep(x,value(t,prob,d))
        add(k,decisions(forecast(pair,t),y))
    z=fitmap(ca,a['delta'],c)
    pos=z[...,None,:]-np.array(goals)[:,None]*[1.,0.,0.]
    dist=np.linalg.norm(pos,axis=-1)
    pair=keep(x,value(2.-dist,prob,3))
    add('nearest',decisions(forecast(pair,t),y))
    controls=[k for k in raw if k not in ['state','full','reference','myopic']]
    for name in ['reference','myopic']:
        best=max(controls,key=lambda k:raw[k].mean())
        raw[name+'_lead']=raw[name]-raw[best]
        raw[name+'_margin']=raw[name]-raw['recent']-.7*(raw['full']-raw['recent'])
    raw['history']=raw['full']-raw['recent']
    raw['information']=raw['state']-raw['recent']
    return {k:paired(v) for k,v in raw.items()}

if __name__=='__main__':
    a=read('train')
    b=read('dev')
    enc=encode(a,b)
    print('sensor moments',enc[3:])
    result={}
    for k,goals in [('main',[.15]),('late',[.14,.16])]:
        v=screen(a,b,enc,goals,.02)
        result[k]=v
        print(k,{key:round(100*val[0],2) for key,val in v.items()},flush=True)
    with (OUT/'screen.json').open('x') as f:
        json.dump(result,f,indent=2)
