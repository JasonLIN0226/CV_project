"""Full catalog gate. No hidden material label in the world model or policy."""
from scripts.aggregate_results.fetch_pairing_catalog import *
from scripts.aggregate_results.fetch_pairing_panel import strongest_single,top,PROD
TASKS={'pickup':[('a',.28,.03),('b',.17,.03)],'offset':[('a',.32,.03),('b',.17,.03)]}

def codebook(ca,h,c,k,kind):
    w=np.bincount(ca[:,k].ravel(),minlength=16)
    a=h if not k else h.T
    f={'sensors':c,'success':a,'marginal':a.mean(1,keepdims=True)}[kind]
    code=KMeans(2,n_init=10,random_state=17).fit(f,sample_weight=w).labels_
    reduced=np.stack([np.average(a[code==j],weights=w[code==j],axis=0) for j in range(2)])
    return code,reduced

def summarize_parts(x,codes,reduced):
    assert np.all(x//16==np.arange(16))
    word=np.zeros(len(x),np.uint16)
    for j in range(16):
        word|=codes[j//8,x[:,j]%16].astype(np.uint16)<<j
    tags=(word[:,None]>>np.arange(16))&1
    q=reduced[tags[:,:8,None],tags[:,None,8:]].reshape(len(x),64)
    return q.argmax(1)

def register(x,code,estimate):
    word=np.zeros(len(x),np.uint16)
    ar=np.arange(len(x))
    for j in range(8):
        word|=code[x[:,j]%16].astype(np.uint16)<<j
    for j in range(8):
        z=(word[:,None]>>np.arange(8))&1
        score=estimate[z,x[:,j+8,None]%16]
        proposal=score.argmax(1)
        prob=score[ar,proposal]
        value=np.rint(prob*3).astype(np.uint16)
        choose=(value>(word>>14))|(j==0)
        action=(8*proposal+j).astype(np.uint16)
        word=np.where(choose,(word&255)|(action<<8)|(value<<14),word)
        assert word.dtype==np.uint16
    return (word>>8)&63

def look(v,p,steps=1):
    results=[]
    for t in range(2,16):
        w=v
        for j in reversed(range(t+1,min(t+1+steps,16))):
            start=16*(j>=8)
            u=w[:,start:start+16]
            w=np.maximum(w[:,:,None],np.maximum(u[:,None],u[None,:]))@(2*p[start:start+16])
        results.append(w)
    return results

def simple_arms(x,t,p,ca,c,design,a,which='near'):
    assert which=='near'
    q=x.astype(np.uint8)
    h=t[:16,:16,0]
    plans=[v[:,:,0] for v in forecast_many(t,p)]
    yield 'ref',retain(q,plans)
    yield 'first_contact',q[:,:2]
    yield 'fifo',q[:,-2:]
    yield 'coverage_time',q[:,[0,-1]]
    yield 'last_each',q[:,[7,15]]
    yield 'first_each',q[:,[0,8]]
    z=q[:,:2].copy()
    rng=np.random.default_rng(77114)
    for j in range(2,16):
        dest=rng.integers(j+1,size=len(q))
        idx=dest<2
        z[idx,dest[idx]]=q[idx,j]
    yield 'reservoir',z
    for j,label in enumerate(['travel','force']):
        for sg,side in [(1,'high'),(-1,'low')]:
            yield side+'_'+label,top(q,c[:,j]*sg)
    for nm,v in main_arms(t,p,which).items():
        if nm!='ref':
            yield nm,act(q,v)
    yield 'one_event',retain(q,look(plans[-1],p))
    u=np.maximum(h[:,None,:],h[None,:,:])@(2*p[16:])
    before=first_stage(q,[u])
    yield 'coverage',retain(np.column_stack((before,q[:,8:])),[plans[-1]]*8)
    for k in ['peak','average','rms']:
        yield 'first_'+k,strongest_single(q,t,k)
    a1=features(a,design)
    means=fitmap(ca,a1,c*2)
    err=np.abs(a1).max(-1,keepdims=True)
    m=dict(mean=-np.abs(means).max(-1),mse=-fitmap(ca,(a1**2).mean(-1,keepdims=True),c*2)[...,0],
           mae=-fitmap(ca,err,c*2)[...,0],excess=-fitmap(ca,np.maximum(err-1.,0.),c*2)[...,0])
    for k,s in m.items():
        yield k,act(q,metric(t,s))

def trainset(a,design):
    pack=setup(reps=48,seed=731140)
    t,y,ta=table(pack,[design])
    return pack[-3],y,t

def run(data,tag,design,save=True):
    a,b,ca,cb,c,shift,scale,x,p,index=data
    x=x.astype(np.uint8)
    t,y,ta=table(data,[design])
    n=len(cb)
    r={}
    timing={}
    logs={}
    def add(k,idx):
        assert idx.min()>=0 and idx.max()<64
        logs[k]=idx.astype(np.uint8)
        r[k]=y[np.arange(len(y)),idx,0].reshape(n,-1).mean(1)
    def measure(k,z):
        assert z.dtype==np.uint8
        add(k,combine(z,t)[:,:,0].argmax(1))
        logs['tokens_'+k]=z
    r['recent']=targets(b,[design]).mean((1,2,3))
    r['reactive']=r['recent']
    r['state']=y.max(1).reshape(n,-1).mean(1)
    measure('full',x)
    measure('empty',x[:,:0])
    r['history']=r['full']-r['recent']
    r['state_gain']=r['state']-r['recent']
    print(tag,'F1', {k:round(v.mean()*100,2) for k,v in r.items()},flush=True)
    start=perf_counter()
    for k,z in simple_arms(x,t,p,ca,c,design,a):
        assert z.nbytes==2*len(x)
        measure(k,z)
        timing[k]=perf_counter()-start
        start=perf_counter()
    h=t[:16,:16,0]
    for kind in ('sensors','success','marginal'):
        cn,val=codebook(ca,h,c,0,kind)
        cf,_=codebook(ca,h,c,1,kind)
        codes=np.stack([cn,cf])
        coarse=np.stack([codes[k][ca[:,k]] for k in (0,1)],axis=1)
        pred=fitmap(coarse,ta,np.eye(2)*10)[:-1,:-1,0]
        add('compact_'+kind,summarize_parts(x,codes,pred))
        add('register_'+kind,register(x,cn,val))
    controls=[k for k in r if k not in ('state','full','history','state_gain','ref')]
    best=max(controls,key=lambda k:r[k].mean())
    r['lead']=r['ref']-r[best]
    r['margin']=r['ref']-r['recent']-.7*r['history']
    record=dict(scores={k:paired(v) for k,v in r.items()},best=best,controls=controls,
                recovery=float((r['ref']-r['recent']).mean()/r['history'].mean()),
                reference_functions_sha=sha(Path(__file__)),model=t.tolist(),probabilities=p.tolist(),center=c.tolist(),
                shift=shift.tolist(),scale=scale.tolist(),seconds=timing,design=design,order='near')
    print(tag,best,record['recovery'],{k:round(v.mean()*100,2) for k,v in r.items()},flush=True)
    if save:
        xt,ytr,model=trainset(a,design)
        np.testing.assert_array_equal(model,t)
        with (PROD/(tag+'.npz')).open('xb') as f:
            np.savez_compressed(f,x=x,y=y.astype(np.uint8),t=t,c=c,xt=xt.astype(np.uint8),index=index.astype(np.uint8),
                                yt=ytr.astype(np.uint8),p=p,**logs)
        record['fixture_means']={k:v.tolist() for k,v in r.items()}
        with (OUT/(tag+'_panel.json')).open('x') as f:
            json.dump(record,f,indent=2)
    return record
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        pack=setup(reps=48)
        for k,d in TASKS.items():
            run(pack,k,d,False)
    elif sys.argv[1]=='development':
        pack=setup('recheck',128,89571)
        for k,d in TASKS.items():
            run(pack,k,d)
