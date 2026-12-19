"""Longer histories, paired probe selection and exact streaming physical controls."""
from time import perf_counter
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from scripts.aggregate_results import physical_fetch_impact_probes as P
from scripts.aggregate_results import physical_fetch_collision as J
from scripts.aggregate_results import physical_fetch_rich as R

C,F = J.C,J.F
STEPS = (5,10,20,40,80)
DROP = np.array([[1,2],[0,2],[0,1]])


def read(split):
    b = J.read(split)
    path = F.WORK/f'length_{split}.npz'
    meta = json.loads((C.OUT/f'length_{split}.json').read_text())
    assert meta['path']==F.sha(path) and meta['protocol']==F.sha(C.OUT/'length.md')
    for key, name in [('source','length'),('simulator','collision')]:
        assert meta[key]==F.sha(F.ROOT/f'scripts/evaluate/physical_fetch_{name}.py')
    draws = dict(np.load(path))
    np.testing.assert_array_equal(draws['seed'],b['seed'])
    np.testing.assert_array_equal(np.sort(draws['order'],axis=1),np.tile(np.arange(80),(len(b['seed']),1)))
    cmd = draws['commands']
    assert np.all(np.diff(np.sort(cmd,axis=2),axis=2)>0) and (cmd%5!=0).all()
    assert np.all((cmd>=35)&(cmd<=95))
    return b, draws


def inputs(d):
    packed = R.pack(d['motion'],.0001)
    assert packed.dtype==np.int16 and packed.shape[-2:]==(26,2)
    obs = P.sensor_features(R.unpack(packed,.0001),None,'motion')
    speed = np.broadcast_to(d['commands'][:,:,None,:,None]/100,(*obs.shape[:-1],1))
    features = np.concatenate([speed,obs],axis=-1)
    return features.reshape(-1,40,features.shape[-1])


def fit_inverse(xt, labels):
    return ExtraTreesRegressor(96,min_samples_leaf=2,max_features='sqrt',random_state=614,n_jobs=1).fit(
        xt.reshape(-1,xt.shape[-1]),np.repeat(labels,40,axis=0))


def combine(record, draws):
    """Cross profiles and order predictions. Each record is evaluated on its own."""
    z = record.reshape(-1,2,3,40,2)
    p = np.concatenate([z[:,0].repeat(3,axis=1),np.tile(z[:,1],(1,3,1,1))],axis=2)
    n = len(p)
    idx = draws['order']
    rows = np.arange(n)[:,None]
    commands = draws['commands'].reshape(n,80)[rows,idx]
    tag = (128*(idx//40)+commands).astype(np.uint8)
    seq = np.take_along_axis(p,idx[:,None,:,None],axis=2)
    return seq.reshape(n*9,80,2),tag.repeat(9,axis=0)


def summarize(seq, address, prior, dual=False):
    width = 4 if dual else 2
    total = np.zeros((len(seq),width,2),np.float64)
    count = np.zeros((len(seq),width),np.uint8)
    rows = np.arange(len(seq))
    for j in range(seq.shape[1]):
        tok = address[:,j]
        loc = (tok//128)*2+(tok%128>=65) if dual else tok//128
        total[rows,loc] += seq[:,j]
        count[rows,loc] += 1
    assert (total.nbytes+count.nbytes)//len(seq)==17*width
    estimate = np.where(count[:,:,None]>0,total/np.maximum(count[:,:,None],1),prior)
    if not dual:
        return estimate.reshape(-1,4)
    return np.concatenate([estimate.reshape(-1,4),count.reshape(-1,2)],axis=1)


def full_read(seq,address,prior):
    # Replay all stored shots using the same per-object arithmetic order.
    raw = []
    for i in range(2):
        valid = address//128==i
        s = np.where(valid[...,None],seq,0.).cumsum(1)[:,-1]
        n = valid.sum(1)[:,None]
        raw.append(np.where(n>0,s/np.maximum(n,1),prior))
    return np.hstack(raw)


def fit_summary(xt,labels,d,prior):
    estimates = np.empty((len(xt),40,2))
    group = np.arange(len(xt))//6
    for fold in range(3):
        mask = group%3==fold
        inv = fit_inverse(xt[~mask],labels[~mask])
        estimates[mask] = inv.predict(xt[mask].reshape(-1,xt.shape[-1])).reshape(-1,40,2)
    s, tags = combine(estimates,d)
    features = np.concatenate([summarize(s[:,:n],tags[:,:n],prior,True) for n in STEPS])
    truth = P.crossed(labels.reshape(-1,2,3,2)).reshape(-1,2)
    target = np.tile(truth,(len(STEPS),1))
    return ExtraTreesRegressor(96,min_samples_leaf=4,max_features=1.,random_state=651,
                               n_jobs=1).fit(features,target)


def evaluate(q,seq,fixture):
    return P.forecast(q,seq.reshape(len(fixture),-1,4),fixture).reshape(-1,16,5)


def writes(pred, tag, model, prior, geometry, early):
    # A vectorized record holds its predicted physical response and its address.
    # Each response is a deterministic function of that raw trial alone.
    copies = 5 if early else 1
    count = len(pred)
    rows = np.arange(count*copies)
    mem = np.tile([0,1],(len(rows),1))
    output = {}
    visited = 0
    for t in range(2,max(STEPS)):
        pool = np.column_stack([mem, np.full(len(mem),t)])
        people = rows//copies
        sets, back = np.unique(np.column_stack([people,pool]),axis=0,return_inverse=True)
        ix = sets[:,1:]
        u = sets[:,0,None]
        all_records = pred[u,ix]
        all_tags = tag[u,ix]
        scores = []
        for keep in ([0,1,2],*DROP):
            scores.append(summarize(all_records[:,keep],all_tags[:,keep],prior))
        params = np.stack(scores,axis=1)
        probs = P.forecast(model,params,np.broadcast_to(geometry,(len(params),3)))
        visited += len(params)*4
        actual = np.take_along_axis(probs[:,0],probs[:,1:].argmax(2),1)[back.reshape(-1)]
        value = actual[rows,:,rows%5] if early else actual.mean(2)
        mem = pool[rows[:,None],DROP[value.argmax(1)]]
        assert (mem[:,0]<mem[:,1]).all() and mem.max()<=t
        if t+1 in STEPS:
            output[t+1] = mem.copy()
    return output,visited


def run():
    start = perf_counter()
    a,at = read('train')
    xt = inputs(at)
    logp = np.log(a['profiles'])
    labels = logp.reshape(-1,2)
    prior = labels.mean(0)
    inverse = fit_inverse(xt,labels)
    print('inverse',perf_counter()-start,flush=True)
    summary = fit_summary(xt,labels,at,prior)
    geom = P.fixture(a['history'])
    q = P.fit_outcome(P.crossed(logp), geom, a['success'])
    fit_time = perf_counter()-start
    print('fitted',fit_time,flush=True)
    if not (C.OUT/'length_dev.json').is_file():
        from time import sleep
        for _ in range(300):
            if (C.OUT/'length_dev.json').is_file():
                break
            sleep(2)
    b,bt = read('dev')
    pred_start = perf_counter()
    xd = inputs(bt)
    pred = inverse.predict(xd.reshape(-1,xd.shape[-1]))
    seq,tags = combine(pred,bt)
    fixture = P.fixture(b['history'])
    t0 = perf_counter()
    late,cost1 = writes(seq,tags,q,prior,geom.mean(0),False)
    t1 = perf_counter()
    print('late reference',t1-t0,flush=True)
    early,cost2 = writes(seq,tags,q,prior,geom.mean(0),True)
    t2 = perf_counter()
    print('early reference',t2-t1,flush=True)
    bank = b['success']
    y = bank.reshape(-1,16,5)
    true = P.crossed(np.log(b['profiles'])).reshape(-1,4)
    recent = P.marginal(q,fixture,P.crossed(logp).reshape(-1,4)).reshape(-1,16,5).argmax(1)
    private = evaluate(q,true,fixture).argmax(1)
    results, by_n = {}, {}
    for n in STEPS:
        values = {'ceiling':bank.max(2).mean((1,2))}
        logs, errors = {}, {}
        def add(k,p):
            values[k] = J.scores(y,p)
            logs[k] = p.tolist()
        def trial(k, parameters):
            m = parameters.reshape(-1,4)
            error = abs(np.exp(m)-np.exp(true)).reshape(-1,2)
            errors[k] = error.mean(0).tolist()
            add(k,evaluate(q,m,fixture).argmax(1))
        add('recent',recent)
        add('private',private)
        part,tag = seq[:,:n],tags[:,:n]
        all_mem = full_read(part,tag,prior)
        streaming = summarize(part,tag,prior)
        np.testing.assert_array_equal(streaming,all_mem)
        trial('full',all_mem)
        trial('mean34',streaming)
        dual = summarize(part,tag,prior,True)
        trial('two_regimes',summary.predict(dual))
        speed = (tag%128).astype(int)
        options = C.simple(tag)
        options = {k:options[k] for k in ('fifo','first','coverage','random')}
        options.update(fast=C.select_by(speed), slow=C.select_by(-speed))
        for amp in (40,55,70,85,95):
            cost = abs(speed-amp)
            i = cost.argmin(1)
            diff = tag//128 != tag[np.arange(len(tag)),i,None]//128
            j = np.where(diff.any(1),np.where(diff,cost,1000).argmin(1),
                         cost.argsort(axis=1,kind='stable')[:,1])
            options['one_'+str(amp)] = np.column_stack([i,j])
        for k,idx in {**options,'causal':late[n]}.items():
            rows = np.arange(len(tag))[:,None]
            trial(k,summarize(part[rows,idx],tag[rows,idx],prior))
        ids = np.arange(len(tag)).repeat(5)
        param = summarize(part[ids[:,None],early[n]],tag[ids[:,None],early[n]],prior)
        goals = np.arange(len(ids))%5
        p = evaluate(q,param,fixture).argmax(1)
        add('hindsight',p[np.arange(len(p)),goals].reshape(-1,5))
        strongest = max([*options,'mean34','two_regimes'],key=lambda k:values[k].mean())
        raw_best = max(options,key=lambda k:values[k].mean())
        values['history_gain'] = values['full']-values['recent']
        values['lead'] = values['causal']-values[strongest]
        values['over_raw'] = values['causal']-values[raw_best]
        values['headroom'] = values['ceiling']-values[strongest]
        values['recovery_excess'] = values['causal']-.7*values['full']-.3*values['recent']
        by_n[n] = values
        results[n] = dict(metrics=C.summarize(values),best=strongest,raw_best=raw_best,actions=logs,
                          mae=errors,retained=late[n].tolist(),known=early[n].tolist())
        print(n,strongest,{k:round(values[k].mean()*100,2) for k in ['full','two_regimes','causal',
                                           'hindsight','history_gain','lead','headroom']},flush=True)
    delta = {k:by_n[80][k]-by_n[5][k] for k in ('recent','full','two_regimes','causal','hindsight','lead')}
    with (C.OUT/'length_model.json').open('x') as f:
        json.dump(dict(results=results,change=C.summarize(delta),fit_seconds=fit_time,
                       evaluation_seconds=perf_counter()-pred_start,projection_seconds=[t1-t0,t2-t1],
                       projection_calls=[cost1,cost2],source=F.sha(__file__),protocol=F.sha(C.OUT/'length_model.md')),
                  f,allow_nan=False)


if __name__=='__main__':
    run()
