"""Does a calibrated virtual force instrument reveal useful information at fixed storage?"""
import json
from time import perf_counter
import numpy as np

from scripts.aggregate_results import physical_fetch_collision as J

C, F = J.C, J.F
SEEDS = (17,29,43)


def read(split):
    a = J.read(split)
    r = json.loads((C.OUT/f'impulse_{split}.json').read_text())
    file = F.WORK/f'impulse_{split}.npy'
    assert r['file']==F.sha(file) and r['protocol']==F.sha(C.OUT/'impulse.md')
    for k,name in [('source','impulse'),('simulator','collision')]:
        assert r[k]==F.sha(F.ROOT/f'scripts/evaluate/physical_fetch_{name}.py')
    a['instrument'] = np.load(file)
    assert np.isfinite(a['instrument']).all()
    return a


def measured(a,b,mode,source,resolution,n):
    def channel(values,train,k):
        edges = np.quantile(train.reshape(-1,8),np.arange(1,k)/k,axis=0)
        return J.expand((values[...,None,:]>=edges).sum(3))
    def force(bank):
        return np.rint(bank['instrument'][...,source]/resolution)
    q = 4 if mode=='joint' else 16
    motion = channel(J.probes(b), J.probes(a), q)
    impact = channel(force(b),force(a),q)
    bins = 4*motion+impact if mode=='joint' else (motion if mode=='motion' else impact)
    order = b['order'][:, :n].repeat(9,axis=0)
    x = (16*order+np.take_along_axis(bins,order,axis=1)).astype(np.uint8)
    return bins,x,b['success'].reshape(-1,16,5)


def packed(x, twin):
    if not twin:
        return J.two_regimes(x,x.shape[1])
    state = np.zeros(len(x),np.uint16)
    for tok in x.T:
        for field in (0,1):
            shift = (8*(tok//128)+4*field).astype(np.uint16)
            old = ((state>>shift)&15).astype(int)
            old[old>8] -= 16
            digit = ((tok%16)//(4**field)%4).astype(int)
            new = np.clip(old+2*digit-3,-7,8)
            # Code 8 represents positive 8. The lower bound excludes negative 8.
            value = (new&15).astype(np.uint16)
            state = (state & ~(np.uint16(15)<<shift)) | (value<<shift)
    result = ((state[:,None] >> (np.arange(4)*4))&15).astype(float)
    result[result>8] -= 16
    return result


def distance(bins, tokens, twin):
    readings = tokens[:,None].astype(int)%16
    obs = bins[:,tokens//16].transpose(1,0,2)
    if twin:
        return (((obs//4-readings//4)**2)+((obs%4-readings%4)**2)).sum(2)
    return ((obs-readings)**2).sum(2)


def model_for(bins, x, y, twin):
    rates = [.001,.003,.01,.03,.1,.3,1.,3.,10.]
    rate,cv = J.tune(distance(bins,x,twin),y,rates)
    m = J.Model(bins,y,rate)
    if twin:
        m.error = distance(bins,np.arange(256)[:,None],True).astype(np.int16)
    return m,cv


def evaluate(a,b,n,mode,source,resolution):
    started = perf_counter()
    twin = mode=='joint'
    bins,xt,yt = measured(a,a,mode,source,resolution,n)
    _,x,y = measured(a,b,mode,source,resolution,n)
    model,cv = model_for(bins,xt,yt,twin)
    costs = {}
    logs = {}
    v = {}
    for k,t in [('recent',x[:,:0]),('full',x)]:
        p = model.predict(t).argmax(1)
        logs[k] = p.tolist()
        v[k] = J.scores(y,p)
    v['history_gain'] = v['full']-v['recent']
    v['joint_gain'] = J.L.factors(b['success'])['joint_gain']
    best = None
    fits = {}
    if min(v['history_gain'].mean(),v['joint_gain'].mean())>=.15:
        for k,early in [('causal',False),('hindsight',True)]:
            start,count = perf_counter(),model.calls
            p, mem = C.reference(model,x,early)
            assert mem.nbytes==2*len(mem)
            costs[k] = [perf_counter()-start,(model.calls-count)/len(mem)]
            logs[k] = p.tolist()
            v[k] = J.scores(y,p)
        rules = C.simple(x)
        j = x.astype(int)//16%8
        rules['fastest'] = C.select_by(j)
        rules['medium_fast'] = C.select_by(-np.minimum(abs(j-3),abs(j-6)))
        rules['contact'] = rules['first']
        rules['high_response'] = rules.pop('motion')
        rules.update({f'balanced_{i}':J.balanced(x,i) for i in range(8)})
        for k,idx in rules.items():
            p = model.predict(np.take_along_axis(x,idx,1)).argmax(1)
            v[k] = J.scores(y,p)
            logs[k] = p.tolist()
        zt,z = packed(xt,twin), packed(x,twin)
        g,_ = J.tune(((zt[:,None]-zt[None])**2).sum(2),yt,[.0001,.0005,.001,.005,.01,.03,.1,.3,1.,3.])
        p = J.probabilities(((z[:,None]-zt[None])**2).sum(2),yt,g).argmax(1)
        v['stream'] = J.scores(y,p)
        logs['stream'] = p.tolist()
        from scripts.evaluate import physical_fetch_gru as G
        for s in SEEDS:
            r = G.fit(xt,yt,x,seed=s)
            v[f'gru_{s}'] = J.scores(y,r['decisions'])
            logs[f'gru_{s}'] = r['decisions'].tolist()
            fits[s] = dict(state=r['state'].tolist(),seconds=r['seconds'],parameters=r['parameter_count'])
        v['gru'] = np.mean([v[f'gru_{s}'] for s in SEEDS],axis=0)
        best = max([*rules,'recent','stream','gru'],key=lambda k:v[k].mean())
        v['gap'] = v['causal']-v[best]
        v['excess'] = v['causal']-.7*v['full']-.3*v['recent']
        idx = np.array(list(J.combinations(range(n),2)))
        pair = model.predict(x[:,idx].reshape(-1,2)).argmax(1).reshape(len(x),-1,5)
        ok = np.take_along_axis(y,pair,1)
        v['pair_bound'] = ok.mean(2).max(1).reshape(-1,9).mean(1)
        v['headroom'] = v['pair_bound']-v[best]
        assert (v['headroom']>=v['gap']-1e-10).all()
    keys = ('full','history_gain','causal','hindsight','gru','stream','gap','headroom')
    print(n,mode,source,resolution,best,{k:round(float(v[k].mean())*100,2) for k in keys if k in v},flush=True)
    return dict(metrics=C.summarize(v),logs=logs,fits=fits,best=best,costs=costs,cv=cv,
                rate=model.gamma,seconds=perf_counter()-started)


if __name__=='__main__':
    a,b = (read(s) for s in ('train','dev'))
    bank = json.loads((C.OUT/'collision_model.json').read_text())['results']
    record = {}
    for n in (8,16):
        original = evaluate(a,b,n,'motion',0,.1)
        assert original['logs']['full']==bank[str(n)]['actions']['full']
        for mode in ('joint','force'):
            for source in (0,1):
                for res in (.1,.5):
                    key = f'{n}_{mode}_{source}_{res}'
                    record[key] = evaluate(a,b,n,mode,source,res)
    with (C.OUT/'impulse_controls.json').open('x') as f:
        json.dump(dict(results=record,source=F.sha(__file__),protocol=F.sha(C.OUT/'impulse_controls.md')),
                  f,allow_nan=False)
