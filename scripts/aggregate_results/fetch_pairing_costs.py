"""Check FetchPairing qualification and build terminal costs only for eligible panels."""
import numpy as np
import json,sys
from time import perf_counter
from scripts.aggregate_results.fetch_pairing import OUT,WORK,sha,paired
BASE=WORK/'rack'
GRU_SEEDS=(17,29,43)
def gate(tag):
    panel=json.loads((OUT/f'{tag}_panel.json').read_text())
    r={k:np.array(v) for k,v in panel['fixture_means'].items()}
    gru=[]
    for seed in GRU_SEEDS:
        rec=json.loads((OUT/f'{tag}_gru{seed}.json').read_text())
        if rec['input_sha']!=sha(BASE/f'{tag}.npz'):
            raise ValueError(f'GRU seed {seed} used a different {tag} panel')
        gru.append(np.array(rec['fixture_means']))
    r['gru']=np.mean(gru,0)
    k=max(panel['controls']+['gru'],key=lambda name:r[name].mean())
    lead=r['ref']-r[k]
    valid=(r['history'].mean()>=.15 and r['margin'].mean()>=0 and lead.mean()>=.1)
    return dict(eligible=bool(valid),best=k,lead=paired(lead),history=paired(r['history']),
                recovery=panel['recovery'],gru=paired(r['gru']),reference=paired(r['ref']))
def decode(x,c):
    assert x.dtype==np.uint8
    s=x%16
    return np.concatenate([np.eye(16,dtype=np.float32)[s],c[s].astype(np.float32),
                ((x//16)/7.5-1)[...,None],((x//128)*2.-1)[...,None]],-1).astype(np.float32)
def forecast(x,t):
    grid=np.full((len(x),16),16,int)
    grid[np.arange(len(x))[:,None],x//16]=x%16
    return t[grid[:,:8,None],grid[:,None,8:],0].reshape(len(x),64)
def rank(q,y):
    # Group tied scores into their average rank before computing disagreeing pairs.
    order=np.argsort(q,axis=1,kind='stable')
    sort=np.take_along_axis(q,order,1)
    i=np.arange(q.shape[1])
    left=np.maximum.accumulate(np.where(np.column_stack([np.ones(len(y),bool),np.diff(sort,axis=1)!=0]),i,0),1)
    right=np.minimum.accumulate(np.where(np.column_stack([np.diff(sort,axis=1)!=0,np.ones(len(y),bool)]),i,len(i))[:,::-1],1)[:,::-1]
    u=(np.take_along_axis(y,order,1)*(left+right)).sum(1)/2
    n=y.sum(1).astype(float)
    div=n*(len(i)-n)
    return np.divide(div-u+n*(n-1)/2,div,where=div>0,out=np.zeros(len(y)))
def losses(q,y,full):
    a=q.argmax(1)
    won=y[np.arange(len(y)),a].astype(float)
    return dict(regret=y.max(1)-won,mse=((q-y)**2).mean(1),rank=rank(q,y),
                imitation=((q-full)**2).mean(1),success=won,action=a)
def prepare(tag):
    qualification=gate(tag)
    if not qualification['eligible']:
        raise RuntimeError(f'{tag} did not pass E3 qualification')
    start=perf_counter()
    with np.load(BASE/f'{tag}.npz') as b:
        x,y,t=b['xt'],b['yt'][...,0],b['t']
    full=forecast(x,t)
    costs={k:np.zeros((len(x),16,16),np.float32) for k in ['regret','mse','imitation','rank']}
    for j in range(1,16):
        for i in range(j):
            q=forecast(x[:,[i,j]],t)
            v=losses(q,y,full)
            for k in costs:
                costs[k][:,i,j]=v[k]
    with (BASE/f'{tag}_cost.npz').open('xb') as f:
        np.savez(f,**costs)
    info=dict(input_sha=sha(BASE/f'{tag}.npz'),cost_sha=sha(BASE/f'{tag}_cost.npz'),seconds=perf_counter()-start,
           forecasts=len(x)*120,imitation_full=len(x),rows=len(x),qualification=qualification)
    with (OUT/f'{tag}_costs.json').open('x') as f:
        json.dump(info,f,indent=2)
    print(info,flush=True)
if __name__=='__main__' and sys.argv[1]=='prepare':
    prepare(sys.argv[2])
