"""Development qualification on the two-window task, with per-fixture records."""
from scripts.aggregate_results.fetch_pairing_staging import *
TASK=[('a',.32,.05),('b',.22,.05)]
PROD=WORK/'rack'
PROD.mkdir(exist_ok=True,parents=True)

def strongest_single(x,t,k):
    q=t[:16,:16,0]
    g={'peak':q.max(1),'average':q.mean(1),'rms':(q**2).mean(1)**.5}[k]
    first=x[:,0]
    for j in range(1,8):
        first=np.where(g[x[:,j]%16]>g[first%16],x[:,j],first)
    second=x[:,8]
    for j in range(9,16):
        second=np.where(q[first%16,x[:,j]%16]>q[first%16,second%16],x[:,j],second)
    return np.column_stack([first,second])

def top(x,quality):
    pair=x[:,:2]
    for t in range(2,16):
        z=np.column_stack((pair,x[:,t]))
        pair=np.take_along_axis(z,np.argsort(-quality[z%16],axis=1,kind='stable')[:,:2],axis=1)
    return pair

def relabel(x,y):
    assert np.all(x//128==np.arange(16)//8)
    i=x[:,:8]//16
    j=x[:,8:]//16-8
    new_index=(i[:,:,None]*8+j[:,None,:]).reshape(len(x),64)
    return x%16+16*np.arange(16),y[np.arange(len(x))[:,None],new_index]

def prepare(split='dev',design=TASK,mode='near',reps=128,bits=4,fit_n=128):
    q=load_motion('train')
    a={k:v[:fit_n] for k,v in q.items()}
    b=load_motion(split) if split!='pilot' else {k:v[fit_n:] for k,v in q.items()}
    enc=encode(a,b,bits=bits)
    t,x,y,p,yt,yd,a1=context(a,b,enc,design,reps,mode)
    ca,cb,c,mean,std=enc
    xt,ytr=rack(ca,yt,16,15788)
    xt=order_input(xt,mode)
    x,y=relabel(x,y)
    xt,ytr=relabel(xt,ytr)
    return a,b,enc,t,x,y,p,yt,yd,a1,xt,ytr

def summarize(rows):
    return {k:paired(v) for k,v in rows.items()}

def panel(split='dev',design=TASK,mode='near',reps=128,fit_n=128,save=True,tag='rack'):
    a,b,enc,t,x,y,p,yt,yd,a1,xt,ytr=prepare(split,design,mode,reps,fit_n=fit_n)
    assert b['contact'][...,0].all() and not b['violation'].any()
    ca,cb,c,mean,std=enc
    n=len(yd)
    r={}
    logs={}
    elapsed={}
    def log(name,q):
        logs[name]=q.argmax(1)[:,0].astype(np.uint8)
        r[name]=decisions(q,y).reshape(n,-1).mean(1)
    def score(k,pair):
        start=perf_counter()
        z=pair() if callable(pair) else pair
        q=combine(z,t)
        elapsed[k]=perf_counter()-start
        log(k,q)
        logs['tokens_'+k]=z.astype(np.uint8)
    assert x.min()>=0 and x.max()<256
    assert np.all(x//16==np.arange(16))
    r['recent']=yd.mean((1,2,3))
    r['reactive']=r['recent']
    r['state']=yd.max((1,2,3))
    score('full',x)
    score('empty',x[:,:0])
    r['informed_minus_common']=r['state']-r['recent']
    r['history']=r['full']-r['recent']
    print('F1',summarize(r),flush=True)
    assert np.array_equal(y.max(1).reshape(n,-1).mean(1),r['state'])
    assert np.array_equal(y.mean((1,2)).reshape(n,-1).mean(1),r['recent'])
    score('first_contact',x[:,:2])
    score('fifo',x[:,-2:])
    score('coverage',x[:,[0,-1]])
    score('last_each',x[:,[7,15]])
    score('first_each',x[:,[0,8]])
    rng=np.random.default_rng(77114)
    def reservoir():
        z=x[:,:2].copy()
        for j in range(2,16):
            dest=rng.integers(j+1,size=len(x))
            idx=dest<2
            z[idx,dest[idx]]=x[idx,j]
        return z
    score('reservoir',reservoir)
    for j,label in enumerate(['travel','force']):
        for sg,side in [(1,'high'),(-1,'low')]:
            score(side+'_'+label,lambda:top(x,c[:,j]*sg))
    for nm,v in main_arms(t,p,mode).items():
        score(nm,lambda:act(x,v))
    for k in ['peak','average','rms']:
        score('first_'+k,lambda:strongest_single(x,t,k))
    means=fitmap(ca,a1,c)
    err=np.abs(a1).max(-1,keepdims=True)
    h=dict(mean=-np.abs(means).max(-1),mse=-fitmap(ca,(a1**2).mean(-1,keepdims=True),c)[...,0],
           mae=-fitmap(ca,err,c)[...,0],excess=-fitmap(ca,np.maximum(err-1.,0.),c)[...,0])
    for k,s in h.items():
        score(k,lambda:act(x,metric(t,s)))
    for k,q in compressed_rack(ca,yt,x,t,c).items():
        log('compact_'+k,q)
    controls=[k for k in r if k not in ('state','full','history','informed_minus_common','ref')]
    best=max(controls,key=lambda k:r[k].mean())
    r['lead']=r['ref']-r[best]
    r['margin']=r['ref']-r['recent']-.7*r['history']
    record=dict(scores=summarize(r),best=best,controls=controls,recovery=float((r['ref']-r['recent']).mean()/r['history'].mean()),
                reference_functions_sha=sha(Path(__file__)),model=t.tolist(),probabilities=p.tolist(),center=c.tolist(),
                shift=mean.tolist(),scale=std.tolist(),seconds=elapsed,design=design,order=mode)
    print(tag,best,record['recovery'],{k:round(v.mean()*100,2) for k,v in r.items()},flush=True)
    if save:
        with (PROD/(tag+'.npz')).open('xb') as f:
            np.savez_compressed(f,x=x.astype(np.uint8),y=y.astype(np.uint8),t=t,c=c,xt=xt.astype(np.uint8),
                                yt=ytr.astype(np.uint8),p=p,**logs)
        record['fixture_means']={k:v.tolist() for k,v in r.items()}
        with (OUT/(tag+'_panel.json')).open('x') as f:
            json.dump(record,f,indent=2)
    return record
if __name__=='__main__':
    panel()
