"""E2/F1. What can separate single-puck trials reveal about a later joint impact?"""
from itertools import combinations
import json
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_load as L
C, F = L.C, L.F


def read(split):
    meta = json.loads((C.OUT/f'collision_{split}.json').read_text())
    assert meta['protocol']==F.sha(C.OUT/'collision.md')
    for key, file in [('source', 'collision'), ('launcher', 'launch')]:
        assert meta[key]==F.sha(F.ROOT/f'scripts/evaluate/physical_fetch_{file}.py')
    path = F.WORK/f'collision_{split}.npz'
    assert meta['bank']==F.sha(path)
    bank = dict(np.load(path))
    np.testing.assert_array_equal(bank['success'], (bank['distance']<.05)&~bank['violation'][..., None])
    return bank


def probes(b):
    return np.stack([b['cal_traces'][:, i, :, :, -1, 3+3*i]-b['cal_history'][:, i, -1, 3+3*i, None, None]
                     for i in (0, 1)], axis=1)


def expand(values):
    return np.concatenate([values[:, 0].repeat(3, axis=1), np.tile(values[:, 1], (1, 3, 1))],
                          axis=2).reshape(len(values)*9, -1)


def inputs(a, b, n):
    cut = np.quantile(probes(a).reshape(-1, 8), np.arange(1, 16)/16, axis=0)
    bins = expand((probes(b)[..., None, :]>=cut).sum(3))
    order = b['order'][:, :n].repeat(9, axis=0)
    x = (order*16+np.take_along_axis(bins, order, 1)).astype(np.uint8)
    return bins, x, b['success'].reshape(-1,16,5)


def probabilities(distance, y, gamma):
    w = np.exp(-gamma*(distance-distance.min(1, keepdims=True)))
    p = (w/w.sum(1, keepdims=True)) @ y.reshape(len(y), -1)
    assert np.isfinite(p).all()
    return p.reshape(len(p), 16, 5)


def tune(d, y, grid):
    fold = np.arange(len(y))//9%6
    values = []
    for rate in grid:
        out = np.empty(y.shape, dtype=float)
        for j in range(6):
            keep = fold!=j
            out[~keep] = probabilities(d[~keep][:,keep], y[keep], rate)
        values.append(float(np.mean((out-y)**2)))
    return grid[np.argmin(values)], dict(zip(map(str,grid), values))


class Model:
    def __init__(self, bins, y, gamma):
        idx = np.arange(256)
        self.error = ((bins[:,idx//16].T-idx[:,None]%16)**2).astype(np.int16)
        self.y = y.reshape(len(y),-1).astype(float)
        self.calls = 0
        self.gamma = gamma

    def predict(self, x):
        self.calls += len(x)
        return np.concatenate([probabilities(self.error[x[j:j+384]].sum(1), self.y, self.gamma)
                               for j in range(0,len(x),384)])


def scores(y, pred):
    return np.take_along_axis(y, pred[:, None], axis=1).reshape(-1,9*5).mean(1)


def two_regimes(x, n):
    # One bit per unit deviation from zero, signed sum ranges from -120 to 120.
    z = np.zeros((len(x), 2), dtype=np.int8)
    rows = np.arange(len(x))
    for tok in x.T:
        col = tok//128
        z[rows,col] = z[rows,col].astype(int)+(2*(tok%16).astype(int)-15)
    assert z.nbytes==2*len(x)
    return z.astype(float)


def balanced(x, speed):
    names = x//16
    priority = abs(names.astype(int)%8-speed)
    order = np.argsort(priority, axis=1, kind='stable')
    i = order[:,0]
    other = names//8!=names[np.arange(len(x)), i, None]//8
    j = np.where(other.any(1), np.where(other, priority, 100).argmin(1), order[:,1])
    return np.column_stack([i,j])


def controls(x, y, model, xt, yt, v, logs):
    ids = x.astype(int)//16%8
    rules = C.simple(x)
    rules.update(fastest=C.select_by(ids), medium_fast=C.select_by(-np.minimum(abs(ids-3),abs(ids-6))))
    rules.update({f'balanced_{i}':balanced(x, i) for i in range(8)})
    for key, idx in rules.items():
        p = model.predict(np.take_along_axis(x, idx, 1)).argmax(1)
        v[key] = scores(y,p)
        logs[key] = p.tolist()
    for key, early in [('causal',False),('hindsight',True)]:
        p, mem = C.reference(model, x, early)
        v[key] = scores(y,p)
        logs[key] = p.tolist()
        assert mem.nbytes==2*len(mem)
    z, zt = [two_regimes(s, s.shape[1]) for s in (x,xt)]
    grid = [.0001, .0005, .001, .005, .01, .03, .1]
    g, _ = tune(((zt[:,None]-zt[None])**2).sum(2), yt, grid)
    p = probabilities(((z[:,None]-zt[None])**2).sum(2),yt,g).argmax(1)
    v['stream'] = scores(y,p)
    logs['stream'] = p.tolist()
    pairs = np.array(list(combinations(range(x.shape[1]),2)))
    pred = model.predict(x[:, pairs].reshape(-1,2)).argmax(1).reshape(len(y),-1,5)
    obs = np.take_along_axis(y,pred,axis=1)
    v['privileged_pair'] = obs.mean(2).max(1).reshape(-1,9).mean(1)
    best = max([*rules,'stream','recent'],key=lambda k:v[k].mean())
    v['gap'] = v['causal']-v[best]
    v['headroom'] = v['privileged_pair']-v[best]
    v['recovery_excess'] = v['causal']-.7*v['full']-.3*v['recent']
    return best


def screen(a, b, n):
    before = perf_counter()
    bins, xt, yt = inputs(a,a,n)
    _, x, y = inputs(a,b,n)
    idx = xt//16
    dist = (((xt%16)[:,None].astype(int)-bins[:,idx].transpose(1,0,2))**2).sum(2)
    g, cv = tune(dist,yt,[.001,.003,.01,.03,.1,.3,1.,3.])
    model = Model(bins,yt,g)
    raw = L.factors(b['success'])
    v = {k.replace('mass_', 'far_').replace('track_', 'near_'):p for k,p in raw.items()}
    logs = {}
    for k, tokens in [('full', x), ('recent', x[:, :0])]:
        pred = model.predict(tokens)
        v[k] = scores(y,pred.argmax(1))
        logs[k] = pred.argmax(1).tolist()
        v[k+'_brier'] = ((pred-y)**2).reshape(len(b['seed']),-1).mean(1)
    v['history_gain'] = v['full']-v['recent']
    z, zd = [np.log(expand(d['profiles'])) for d in (a,b)]
    sd = z.std(0)
    def physical(t):
        return (((t[:,None]-z[None])/sd)**2).sum(2)
    private, cv2 = tune(physical(z),yt,[.025,.05,.10,.25,.5,1.,2.,4.])
    state = probabilities(physical(zd),yt,private).argmax(1)
    logs['private'] = state.tolist()
    v['private'] = scores(y,state)
    v['paired_private'] = v['private']-v['full']
    best = None
    if min(v['joint_gain'].mean(),v['history_gain'].mean()) >= .15:
        best = controls(x,y,model,xt,yt,v,logs)
    print(n,best,{k:round(v[k].mean()*100,2) for k in ('near_gain','far_gain','joint_gain','ceiling','recent',
                                                    'full','history_gain','private','causal','gap') if k in v})
    return dict(metrics=C.summarize(v),actions=logs, best=best, seconds=perf_counter()-before, inverse=g,
                train_loss=cv, private_inverse=private, private_loss=cv2)


def run():
    a,b = (read(k) for k in ('train','dev'))
    assert not np.intersect1d(a['seed'], b['seed']).size
    contact = b['contacts']
    outcomes = b['success']
    audit = dict(pair=int(contact[...,0].sum()), gripper_far=int(contact[...,1].sum()),
                 gripper_near=int(contact[...,2].sum()), size=int(outcomes[...,0].size),
                 successes_without_impact=outcomes[~contact[...,0]].sum(0).tolist(),
                 all_success=outcomes.sum((0,1,2)).tolist(),violation=int(b['violation'].sum()))
    print(audit)
    out = {n:screen(a,b,n) for n in (8,16)}
    with (C.OUT/'collision_model.json').open('x') as f:
        json.dump(dict(results=out,audit=audit,source=F.sha(__file__),
                       protocol=F.sha(C.OUT/'collision_model.md')),f,allow_nan=False)


if __name__=='__main__':
    run()
