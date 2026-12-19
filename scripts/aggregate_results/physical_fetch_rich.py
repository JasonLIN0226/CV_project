"""Two raw motion records under the same physical inverse and joint outcome models as F1."""
import json
from time import perf_counter
import numpy as np
from scripts.aggregate_results import physical_fetch_impact_probes as P
from scripts.aggregate_results import physical_fetch_collision as J

C, F = J.C, J.F


def pack(motion, unit):
    if unit==0:
        return motion.copy()
    u = np.rint(motion/unit)
    assert np.max(abs(u)) < 32768
    return u.astype(np.int16)


def unpack(motion, unit):
    return motion.astype(float)*unit if unit else motion


def queries(features, ids, inverse):
    n, length = ids.shape
    rows = np.arange(n)[:, None]
    obs = features[rows,ids]
    # Only the selected active addresses and the associated features survive.
    sampled = np.zeros((n,16,obs.shape[-1]))
    mask = np.zeros((n,16), bool)
    sampled[rows, ids] = obs
    mask[rows,ids] = True
    z = P.panel(sampled.reshape(n,2,8,-1),mask.reshape(n,2,8))
    params = inverse[0].predict(z.reshape(n*2,-1)).reshape(n,2,2)
    params[~mask.reshape(n,2,8).any(2)] = inverse[1]
    return params.reshape(n,4)


def project(observations, schedule, inv, model, geom, early):
    goals = 5 if early else 1
    order = schedule.repeat(goals, axis=0)
    users = np.arange(len(order))//goals
    idx = np.arange(len(users))
    mem = order[:,:2]
    def predict(u, ids):
        # The raw bank is immutable. At each visit read only the available records.
        unique, back = np.unique(np.column_stack([u,ids]), axis=0, return_inverse=True)
        resident = unique[:,1:]
        records = observations[unique[:,0,None],resident]
        values = np.zeros((len(unique),16,records.shape[-1]))
        values[np.arange(len(unique))[:,None],resident] = records
        par = queries(values,resident,inv)
        q = P.forecast(model,par[:,None],np.broadcast_to(geom,(len(par),3)))[:,0]
        return q[back.reshape(-1)]
    for current in order[:,2:].T:
        pool = np.column_stack([mem,current])
        options = pool[:,[[1,2],[0,2],[0,1]]]
        q = predict(users,pool)
        pred = predict(users.repeat(3),options.reshape(-1,2)).argmax(1).reshape(-1,3,5)
        chosen = np.take_along_axis(q,pred,axis=1)
        val = chosen[idx,:,idx%5] if early else chosen.mean(2)
        mem = options[idx,val.argmax(1)]
    return mem


def run(a,b,unit,outcome,tg):
    start = perf_counter()
    def records(bank):
        raw = P.displacement(bank['cal_history'],bank['cal_traces'])
        packed = pack(raw, unit)
        x = unpack(packed, unit)
        feat = P.sensor_features(x,None,'motion')
        return feat, 1+52*packed.itemsize
    incoming, size = records(b)
    xt, _ = records(a)
    inverse = P.fit_inverse(xt,np.log(a['profiles']))
    y = b['success'].reshape(-1,16,5)
    x = np.concatenate([incoming[:,0].repeat(3,axis=1),np.tile(incoming[:,1],(1,3,1,1))],axis=2)
    x = x.reshape(len(y),16,-1)
    schedule = b['order'][:,:8].repeat(9,axis=0)
    rest = P.fixture(b['history'])
    logs, metrics = {}, {}
    def save(k,p):
        metrics[k] = J.scores(y,p)
        logs[k] = p.tolist()
    info = P.crossed(np.log(a['profiles'])).reshape(-1,4)
    prior = P.marginal(outcome,rest,info)
    save('recent',prior.reshape(len(y),16,5).argmax(1))
    q = queries(x,schedule,inverse)
    oracle = P.infer(inverse,incoming,P.presence(b['order'],8))
    np.testing.assert_allclose(q,P.crossed(oracle).reshape(-1,4),atol=1.e-14,rtol=0)
    save('full',P.forecast(outcome,q.reshape(-1,9,4),rest).reshape(len(y),16,5).argmax(1))
    pairs = np.array(list(J.combinations(range(8),2)))
    predictions = []
    for i,j in pairs:
        est = queries(x,schedule[:,[i,j]],inverse)
        p = P.forecast(outcome,est.reshape(-1,9,4),rest)
        predictions.append(p.reshape(len(y),16,5).argmax(1))
    pred = np.stack(predictions,axis=1)
    obs = np.take_along_axis(y,pred,axis=1)
    metrics['pair_bound'] = obs.mean(2).max(1).reshape(-1,9).mean(1)
    metrics['early_bound'] = obs.max(1).reshape(-1,45).mean(1)
    def selected(idx):
        lookup = np.zeros((8,8),int)
        lookup[tuple(pairs.T)] = np.arange(len(pairs))
        j = lookup[tuple(np.sort(idx,axis=1).T)]
        return pred[np.arange(len(idx))//(len(idx)//len(pred)),j]
    tokens = schedule.astype(np.uint8)*16
    simple = C.simple(tokens)
    rules = {k:simple[k] for k in ('first','fifo','coverage','random')}
    rules.update({f'balanced_{i}':J.balanced(tokens,i) for i in range(8)})
    rules['fastest'] = C.select_by(schedule%8)
    for k,ids in rules.items():
        save(k,selected(ids))
    writes = {}
    for early,k in [(False,'causal'),(True,'hindsight')]:
        mem = project(x,schedule,inverse,outcome,tg,early)
        writes[k] = mem.tolist()
        match = (schedule.repeat(5 if early else 1,axis=0)[:,None,:]==mem[:,:,None])
        assert match.sum(2).min()==1
        p = selected(match.argmax(2))
        if early:
            p = p[np.arange(len(p)),np.arange(len(p))%5].reshape(-1,5)
        save(k,p)
    best = max(rules,key=lambda k:metrics[k].mean())
    metrics['history_gain'] = metrics['full']-metrics['recent']
    metrics['over_simple'] = metrics['causal']-metrics[best]
    metrics['upper_gap'] = metrics['pair_bound']-metrics[best]
    metrics['excess'] = metrics['causal']-.7*metrics['full']-.3*metrics['recent']
    assert np.all(metrics['pair_bound']>=metrics['causal']-1.e-10)
    print(unit,best,{k:round(100*t.mean(),2) for k,t in metrics.items() if k in
                     ['full','recent','causal','hindsight','pair_bound',best,'upper_gap','over_simple']},flush=True)
    return dict(metrics=C.summarize(metrics),best=best,actions=logs,addresses=writes,record_bytes=size,
                seconds=perf_counter()-start)


if __name__=='__main__':
    a,b = J.read('train'),J.read('dev')
    rest = P.fixture(a['history'])
    model = P.fit_outcome(P.crossed(np.log(a['profiles'])),rest,a['success'])
    results = {label:run(a,b,s,model,rest.mean(0)) for label,s in [('sim',0.),('tenth',.0001),('mm',.001)]}
    with (C.OUT/'rich.json').open('x') as f:
        json.dump(dict(results=results,source=F.sha(__file__),protocol=F.sha(C.OUT/'rich.md')),f,allow_nan=False)
