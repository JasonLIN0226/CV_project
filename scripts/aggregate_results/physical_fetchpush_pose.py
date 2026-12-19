"""Matched history and physical-policy controls on the new two-axis FetchPush bank."""
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_capacity as K
from scripts.evaluate import physical_fetchpush_pose as P

L = P.L
C = K.E.C
OUT = P.OUT
TASKS = ('pose', 'translate', 'rotate')
SEEDS = (17,29,43)


def read(split):
    rec = json.loads((OUT/f'{split}.json').read_text())
    f = P.WORK/f'{split}.npz'
    assert [rec[s] for s in ('sha256','source','restore','protocol')] == [
        L.sha(path) for path in (f,P.__file__,L.__file__,OUT/'protocol.md')]
    with np.load(f) as d:
        bank = {s:d[s] for s in d.files if s not in ('xyz','axes','action')}
    np.testing.assert_array_equal(bank['seed'], rec['seeds'])
    assert bank['pose'].shape == (rec['n'],9,16,5)
    return bank


def encode(b, sensor):
    invalid = b['violation'] | (b['tilt']>10)
    if sensor == 'translate':
        val = np.where(b['violation'],15,np.clip(np.rint(-b['delta'][...,0]/.015),0,14))
    elif sensor == 'yaw':
        val = np.where(invalid,15,np.clip(np.rint(b['yaw']/7.5)+7,0,14))
    elif sensor == 'coarse':
        status = np.where(invalid,0,1+(b['distance']<.05))
        val = 5*status+b['yaw_error'].argmin(-1)
    else:
        raise ValueError(sensor)
    return val.astype(np.uint8).reshape(-1,16)


def tokens(bank,sensor):
    bins = encode(bank,sensor)
    ids = bank['sequence'][:,:8].repeat(9,0)
    assert np.all(np.diff(np.sort(ids,1),axis=1)>0)
    return (16*ids+np.take_along_axis(bins,ids,1)).astype(np.uint8)


class Model(C.Model):
    def __init__(self,bins,y):
        self.calls = 0
        self.y = y.reshape(len(y),-1).astype(float)
        self.prior = y.mean(0)
        self.observed = np.empty((256,5))
        self.error = np.zeros((256,len(bins)),float)
        for i in range(256):
            a = i//16
            match = bins[:,a]==i%16
            self.error[i] = (2/1.3)*(~match)
            self.observed[i] = y[match,a].mean(0) if match.any() else self.prior[a]
        self.gains = np.maximum(0,self.observed-self.prior.max(0))

    def predict(self,x):
        p = super().predict(x)
        p[np.arange(len(x))[:,None], x//16] = self.observed[x]
        return p


def response(model,x,slots,minimum):
    default = model.prior.argmax(0)
    mask = np.arange(4)*4
    code = np.full(len(x), (default[slots]<<mask).sum(), dtype=np.uint16)
    for t in x.T:
        for i,goal in enumerate(slots):
            val = model.observed[t,goal]
            good = (val >= minimum) & (val > model.prior[:,goal].max())
            word = code[good] & np.uint16(65535 ^ (15<<(4*i)))
            code[good] = word | ((t[good].astype(np.uint16)>>4)<<(4*i))
    act = np.tile(default,(len(x),1))
    act[:,slots] = (code[:,None]>>mask)&15
    return act,code


def recent(train,dev,yt):
    def geo(b):
        u = b['history'][:,-1]
        return u[:,3:5]-u[:,:2]
    w = np.exp(-.5*((geo(dev)[:,None]-geo(train)[None])**2).sum(2)/1e-6)
    p = (w @ yt.reshape(len(w.T),9,-1).mean(1)).reshape(-1,16,5)
    return p.argmax(1).repeat(9,0)


def scoring(y, act):
    return np.take_along_axis(y,act[:,None,:],axis=1)[:,0].mean(1)


def evaluate(a,b,task,sensor,gru):
    yt = a[task].reshape(-1,16,5)
    y = b[task].reshape(-1,16,5)
    model = Model(encode(a,sensor),yt)
    train = tokens(a,sensor)
    x = tokens(b,sensor)
    assert np.all(x//16==b['sequence'][:,:8].repeat(9,0))
    rows = np.arange(len(x))
    logs, raw = {}, {}
    start = perf_counter()
    def save(k,act,mem=None):
        assert act.shape==(len(x),5) and np.all((act>=0)&(act<16))
        raw[k] = K.paired(scoring(y,act))
        logs[k] = dict(actions=act.tolist(), memory=None if mem is None else mem.tolist())
    save('recent',recent(a,b,yt))
    save('prior',model.predict(x[:,:0]).argmax(1))
    save('full',model.predict(x).argmax(1))
    ids = x//16
    mask = np.zeros((len(x),16),bool)
    mask[rows[:,None],ids] = True
    perfect_obs = np.where(mask[:,:,None],np.where(y,2.,-1.),model.prior)
    save('exact_measurement',perfect_obs.argmax(1))
    controls = ['fifo','first','coverage','random','fastest','single_gain','goal_cover']
    for k in controls+['project']:
        mem = K.retain(x,model,2,k)
        save(k,model.predict(mem).argmax(1),mem)
    p,mem = C.reference(model,x,True)
    save('advance',p,mem.reshape(len(x),5,2))
    all_gains = model.gains[(16*np.arange(16)+encode(a,sensor))]
    gain = all_gains.mean(0)
    fixed_values = np.asarray([np.maximum(gain[i],gain[j]).mean() for i,j in combinations(range(16),2)])
    best = list(combinations(range(16),2))[fixed_values.argmax()]
    order = np.r_[best,np.argsort(-gain.mean(1),kind='stable')]
    priority = np.array([np.where(order==i)[0][0] for i in range(16)])
    mem = np.take_along_axis(x,np.argsort(priority[ids],1)[:,:2],1)
    save('target_ids',model.predict(mem).argmax(1),mem)
    controls.append('target_ids')
    slots = np.argsort(-gain.mean(0),kind='stable')[:4]
    for name,cutoff in (('packed75',.75),('packed',0.)):
        act,code = response(model,x,slots,cutoff)
        save(name,act,code)
        controls.append(name)
    up = []
    for j in range(3):
        sub = np.array(list(combinations(range(8),j)), dtype=int)
        picks = model.predict(x[:,sub].reshape(len(x)*len(sub),j)).argmax(1).reshape(len(x),-1,5)
        up.append(np.take_along_axis(y,picks,1))
    table = np.concatenate(up,1)
    raw['privileged'] = K.paired(table.mean(2).max(1))
    raw['privileged_early'] = K.paired(table.max(1).mean(1))
    for k in controls+['project','prior']:
        if k not in ('packed75','packed'):
            assert (scoring(y,np.array(logs[k]['actions']))<=table.mean(2).max(1)).all()
    assert (scoring(y,p)<=table.max(1).mean(1)).all()
    time_cpu = perf_counter()-start
    if gru:
        from scripts.evaluate import physical_fetch_gru as G
        for seed in SEEDS:
            fit = G.fit(train,yt,x,seed)
            k = f'gru_{seed}'
            save(k,fit.pop('decisions'),fit.pop('state'))
            fit.pop('scores')
            logs[k]['fit'] = fit
        raw['gru'] = np.mean([raw[f'gru_{s}'] for s in SEEDS],0)
        controls.append('gru')
    baseline = max(controls,key=lambda k:raw[k].mean())
    for k in ('full','project','exact_measurement'):
        for z in ('recent','prior'):
            raw[k+'_over_'+z] = raw[k]-raw[z]
    raw['recovery_margin'] = raw['project_over_recent']-.70*raw['full_over_recent']
    raw['lead'] = raw['project']-raw[baseline]
    raw['upper_lead'] = raw['privileged']-raw[baseline]
    raw['early_gain'] = raw['advance']-raw['project']
    report = C.summarize(raw)
    K.intervals(report,raw)
    return dict(scores=report, logs=logs, best=baseline, elapsed_without_gru=time_cpu,
                packed_slots=slots.tolist(), preferred_ids=best,
                shared_bytes=sum(d.nbytes for d in (model.observed,model.error,model.y,model.prior,model.gains)))


def run():
    a,b = read('train'),read('dev')
    assert not np.intersect1d(a['seed'], b['seed']).size
    tests = {}
    for task in TASKS:
        raw = K.E.L.factors(b[task])
        raw['recent'] = K.paired(scoring(b[task].reshape(-1,16,5),recent(a,b,a[task].reshape(-1,16,5))))
        stats = C.summarize(raw)
        K.intervals(stats,raw)
        print(task,{k:round(v['mean']*100,2) for k,v in stats.items()},flush=True)
        tests[task] = dict(physics=stats,controls={})
    for task in TASKS:
        if tests[task]['physics']['joint_gain']['mean']<.15:
            continue
        for sensor in dict(pose=['yaw','coarse'],rotate=['yaw'],translate=['translate'])[task]:
            rec = evaluate(a,b,task,sensor,task=='pose')
            tests[task]['controls'][sensor] = rec
            print(task,sensor,rec['best'],{k:round(v['mean']*100,2) for k,v in rec['scores'].items()
                    if k in ('full','prior','project','advance','privileged','lead','recent','exact_measurement',
                             'upper_lead','gru','packed','packed75','goal_cover',rec['best'])}, flush=True)
    paths = [Path(__file__),Path(P.__file__),Path(K.__file__),Path(C.__file__),Path(K.E.L.__file__),
             L.ROOT/'scripts/evaluate/physical_fetch_gru.py', *[OUT/n for n in
             ('protocol.md','controls.md','train.json','dev.json')]]
    return dict(tasks=tests,hashes={str(p.relative_to(L.ROOT)):L.sha(p) for p in paths},numpy=np.__version__)


if __name__=='__main__':
    result = run()
    with (OUT/'scores.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
