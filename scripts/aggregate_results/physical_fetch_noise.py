"""Integrate measurement uncertainty over the sensor bins of the eight-tick signature."""
from time import perf_counter
import json
import numpy as np
from scipy.special import ndtr
from scripts.aggregate_results import physical_fetch_replicate as T

K,H,C,F = T.K,T.H,T.C,T.F


def evidence(x,s,labels,u,t):
    result = np.empty((*t.shape,8))
    categories = np.eye(8)[np.digitize(labels,K.EDGES[1:-1])]
    for amp in np.unique(t):
        rows,ix = np.nonzero(s==amp)
        refs = x[rows,ix]
        masks = categories[rows]
        assert np.all(masks.sum(0)>0)
        unique,back = np.unique(u[t==amp],axis=0,return_inverse=True)
        # The distribution is symmetric. Use the lower tail for numerical stability.
        err = np.abs(unique[:,None]-refs[None])
        prob = np.prod(ndtr((.5-err)/.5)-ndtr((-.5-err)/.5),axis=2)
        estimated = (prob @ masks)/masks.sum(0)
        assert (estimated>0).all() and np.isfinite(estimated).all()
        result[t==amp] = np.log(estimated)[back.reshape(-1)]
    return result


def run():
    start = perf_counter()
    models = T.Models()
    _,at = H.read('train')
    x0 = at['motion'][...,2:10,1].reshape(-1,40,8)/.0001
    b,d = T.read()
    y = b['success'].reshape(-1,16,5)
    truth = T.P.crossed(b['profiles']).reshape(-1,4)
    present = T.P.fixture(b['history'])
    orig = json.loads((C.OUT/'replicate.json').read_text())['results']
    actions,raw = {},{}
    for n in H.STEPS:
        raw[n] = {'recent':np.array(orig[str(n)]['metrics']['recent']['families']),
                  'clean':np.array(orig[str(n)]['metrics']['likelihood']['families']),
                  'ceiling':np.array(orig[str(n)]['metrics']['ceiling']['families'])}
        actions[n] = {}
    for seed in (17,29,43):
        noisy = dict(d,motion=d['motion'].copy())
        x = noisy['motion'][...,1]
        x += np.random.default_rng(seed).normal(0,.00005,size=x.shape)
        obs,addr,old = models.responses(noisy)
        u,t = K.traces(noisy)
        matched = K.ordered(evidence(x0,models.s,models.labels,u,t),noisy)
        rounded = K.ordered(evidence(np.rint(x0),models.s,models.labels,u,t),noisy)
        for n in H.STEPS:
            rows = np.arange(len(addr))
            amp = (addr[:,:n]%128).astype(int)
            i = amp.argmax(1)
            other = addr[:,:n]//128!=addr[rows,i,None]//128
            j = np.where(other.any(1),np.where(other,amp,-1).argmax(1),np.argsort(-amp,axis=1,kind='stable')[:,1])
            idx = rows[:,None],np.column_stack([i,j])
            estimates = dict(mismatched=models.predict(obs,addr,old,n),
                             matched=models.predict(obs,addr,matched,n),
                             rounded=models.predict(obs,addr,rounded,n),
                             fast=models.predict(obs[idx],addr[idx],matched[idx],2))
            for name,par in estimates.items():
                tag = name+'_'+str(seed)
                p = H.evaluate(models.outcome,par,present).argmax(1)
                if name=='mismatched':
                    np.testing.assert_array_equal(p,orig[str(n)]['actions']['noise_'+str(seed)])
                actions[n][tag] = p.tolist()
                raw[n][tag] = T.J.scores(y,p)
                raw[n][tag+'_kg'] = abs(np.exp(par[:,1::2])-truth[:,1::2]).reshape(-1,18).mean(1)
    results = {}
    for n,v in raw.items():
        for name in ('matched','mismatched','rounded','fast'):
            for post in ('','_kg'):
                v[name+post] = np.mean([v[name+'_'+str(s)+post] for s in (17,29,43)],axis=0)
        v['recovery'] = v['matched']-v['mismatched']
        v['over_fast'] = v['matched']-v['fast']
        v['over_rounded'] = v['matched']-v['rounded']
        v['headroom'] = v['ceiling']-v['matched']
        v['clean_minus_matched'] = v['clean']-v['matched']
        print(n,{k:round(v[k].mean(),4) for k in ('clean','mismatched','matched','rounded','fast','matched_kg','headroom')})
        results[n] = dict(metrics=C.summarize(v),actions=actions[n])
    with (C.OUT/'noise.json').open('x') as f:
        json.dump(dict(results=results,source=F.sha(__file__),protocol=F.sha(C.OUT/'noise.md'),
                       seconds=perf_counter()-start),f,allow_nan=False)


if __name__=='__main__':
    run()
