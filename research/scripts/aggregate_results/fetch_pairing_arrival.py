"""Which records survive until the arriving part is tested? Training fixtures only."""
from scripts.aggregate_results.fetch_pairing_staging import *
def compose(responses,score):
    val=responses[:,:2]
    for t in range(2,responses.shape[1]):
        z=allpairs(np.column_stack((val,responses[:,t])))
        s=score[z[:,:,0],z[:,:,1]]
        val=z[np.arange(len(z)),s.argmax(1)]
    return val

def evaluation(near,far,yt,target,t,cb,ca,c,side=0,reps=16):
    from sklearn.cluster import KMeans
    rep=np.random.default_rng(7007)
    n=len(near)
    order=rep.random((n,reps,8)).argsort(-1)
    x=np.take_along_axis(near[:,None],order,-1).reshape(-1,8)
    z=np.broadcast_to(far[:,None],(n,reps,8)).reshape(-1,8)
    xx=x+16*np.arange(8)
    y=np.take_along_axis(target[:,None],order[...,None],axis=2).reshape(-1,8,8)
    def evaluate(q):
        a=q.argmax(1)
        return np.take_along_axis(y,a[:,None,:],axis=1).reshape(n,-1).mean(1)
    def evalpair(pair):
        keep=np.full((len(x),8),16)
        keep[np.arange(len(x))[:,None],pair//16]=pair%16
        return evaluate(t[keep[:,:,None],z[:,None,:]])
    def select(v):
        return evalpair(compose(xx,np.tile(v,(8,8))))
    def both(v):
        return v[:,None]+v[None,:]
    prob=np.bincount(ca[:,1].flatten(),minlength=16)/ca[:,1].size
    p=np.bincount(ca[:,0].flatten(),minlength=16)/ca[:,0].size
    h=t[:16,:16]
    v=np.maximum(np.maximum(h[:,None,:],h[None,:,:]),t[-1,:16])@prob
    u=np.maximum(h[:,None,:],h[None,:,:])@prob
    ref=v.copy()
    mem=xx[:,:2]
    vs=[v]
    for _ in range(5):
        ref=np.maximum(ref[:,:,None],np.maximum(ref[:,None,:],ref[None,:,:]))@p
        vs.append(ref)
    for j in range(2,8):
        k=allpairs(np.column_stack([mem,xx[:,j]]))
        score=vs[7-j][k[:,:,0]%16,k[:,:,1]%16]
        mem=k[np.arange(len(x)),score.argmax(1)]
    res=dict(recent=target.mean((1,2)),state=target.max(1).mean(1),full=evaluate(t[x[:,:,None],z[:,None,:]]),ref=evalpair(mem),
             closest=select(both(h.max(1))),mean=select(both(h@prob)),spread=select(((c[:,None]-c[None,:])**2).sum(-1)),
             response=select(((h[:,None]-h[None,:])**2).sum(-1)),greedy=select(v),coverage=select(u))
    for kind,feature in [('sensor',c),('quality',h),('marginal',(h@prob)[:,None])]:
        code=KMeans(min(4,len(np.unique(feature,axis=0))),n_init=5,random_state=17).fit(feature,sample_weight=p).labels_
        pred=np.array([np.average(h[code==j],axis=0,weights=p[code==j]) for j in range(code.max()+1)])
        res[kind]=evaluate(pred[code[x][:,:,None],z[:,None,:]])
    res['lead']=res['ref']-max([res[k] for k in ['closest','mean','spread','response','sensor','quality','marginal']],key=np.mean)
    res['margin']=res['ref']-.7*res['full']-.3*res['recent']
    return {k:v.mean() for k,v in res.items()}
def run(a,b,enc,design):
    ca,cb,c,_,_=enc
    yt=np.abs(features(a,design)).max(-1)<=1.
    target=np.abs(features(b,design)).max(-1)<=1.
    t=fitmap(ca,yt[...,None],c)[...,0]
    yield evaluation(cb[:,0],cb[:,1],yt,target,t,cb,ca,c)
    yield evaluation(cb[:,1],cb[:,0],yt.transpose(0,2,1),target.transpose(0,2,1),t.T,cb[:,::-1],ca[:,::-1],c)
if __name__=='__main__':
    q=load_motion('train')
    a={k:v[:80] for k,v in q.items()}
    b={k:v[80:] for k,v in q.items()}
    enc=encode(a,b,bits=4)
    result=[]
    for d in candidates():
        for side,r in enumerate(run(a,b,enc,d)):
            result.append([d,side,r])
    with (OUT/'arrival_pilot.json').open('x') as f:
        json.dump(result,f,indent=2)
    for d,side,r in sorted([x for x in result if x[2]['margin']>0],key=lambda x:-x[2]['lead'])[:6]:
        print(d,side,{k:round(v*100,1) for k,v in r.items()})
