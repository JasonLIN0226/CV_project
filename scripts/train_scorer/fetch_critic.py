"""Finite-horizon fitted afterstate values for bounded two-token eviction."""
from pathlib import Path
import json
from time import perf_counter

import numpy as np

from scripts.aggregate_results.fetch_pairing_costs import BASE, forecast, losses
from scripts.train_scorer.fetch_learned import digest, COST_SHA, WORK as ORIGINAL

WORK = Path('build/fetch_critic_20261219')
OUT = Path('runs/fetch_critic_20261219')
LOSSES = ('regret','mse','imitation','rank')


def types(x):
    return x.astype(np.int64) % 16 + 16*(x//128).astype(np.int64)


def fit(x, cost, *, fixed=False, kl=0.):
    """Regress returns onto (step, surviving response types), all feasible prefixes.

    At each t the recorded next symbol is available only as a training input to
    the next write. A score at t is shared across all histories with those
    surviving types. Backups follow this fitted policy, never the clairvoyant
    minimum of trajectory-specific labels. With kl>0 the continuation includes
    the KL penalty relative to uniform. Deploy the modal action in all cases.
    """
    n, length = x.shape
    if length < 3 or length > 16 or cost.shape != (n,length,length) or kl < 0:
        raise ValueError('Expected between three and sixteen symbols and a pair table')
    z = types(x)
    pred = np.zeros((length-2,32,32))
    seen = np.zeros_like(pred,dtype=int)
    tail = cost.astype(np.float64,copy=True)
    for j in range(length-1,1,-1):
        a,b = np.triu_indices(j+1,k=1)
        code = z[:,a]*32+z[:,b]
        target = (cost if fixed else tail)[:,a,b]
        counts = np.bincount(code.ravel(),minlength=1024)
        sums = np.bincount(code.ravel(),weights=target.ravel(),minlength=1024)
        est = np.divide(sums,counts,out=np.full(1024,target.mean()),where=counts>0)
        pred[j-2] = est.reshape(32,32)
        seen[j-2] = counts.reshape(32,32)
        if j==2 or fixed:
            continue
        a,b = np.triu_indices(j,k=1)
        scores = np.stack([est[z[:,u]*32+z[:,v]] for u,v in ((b,[j]),(a,[j]),(a,b))],-1)
        realized = np.stack([tail[:,b,j],tail[:,a,j],tail[:,a,b]],-1)
        if kl == 0:
            selected = np.take_along_axis(realized,scores.argmin(-1)[...,None],-1).squeeze(-1)
        else:
            logw = -(scores-scores.min(-1,keepdims=True))/kl
            logp = logw-np.log(np.exp(logw).sum(-1,keepdims=True))
            selected = (np.exp(logp)*(realized+kl*(logp+np.log(3)))).sum(-1)
        tail[:,a,b] = selected
    return pred, seen


def deploy(x, values):
    m = x[:,:2].copy()
    for j in range(2,x.shape[1]):
        pool = np.column_stack([m,x[:,j]])
        z = types(pool)
        pairs = np.array([[1,2],[0,2],[0,1]])
        s = values[j-2,z[:,pairs[:,0]],z[:,pairs[:,1]]]
        m = np.take_along_axis(pool,pairs[s.argmin(1)],1)
    return m


def train():
    assert digest(ORIGINAL/'costs.npz') == COST_SHA
    with np.load(ORIGINAL/'costs.npz') as data, np.load(BASE/'pickup.npz') as d:
        x, y, table = d['x'], d['y'][...,0], d['t']
        xt = data['x']
        np.testing.assert_array_equal(xt,d['xt'])
        full = forecast(x,table)
        stats, arrays = {}, {}
        for mode in ('future','fixed','kl'):
            for k in LOSSES:
                tag = f'{mode}_{k}'
                cost = data[k]
                scale = float(cost[:,*np.triu_indices(16,k=1)].std())
                lam = scale*.05 if mode=='kl' else 0.
                start = perf_counter()
                values, counts = fit(xt,cost,fixed=mode=='fixed',kl=lam)
                elapsed = perf_counter()-start
                m = deploy(x,values)
                dev = losses(forecast(m,table),y,full)
                stats[tag] = dict(seconds=elapsed, kl=lam, dev={k:float(v.mean()) for k,v in dev.items() if k!='action'})
                arrays[tag] = values
                print(tag, round(dev['success'].mean(),5),round(elapsed,3))
    with (WORK/'critics.npz').open('xb') as f:
        np.savez(f,**arrays,counts=counts)
    with (OUT/'dev.json').open('x') as f:
        json.dump(dict(source=digest(__file__),cost=COST_SHA,weights=digest(WORK/'critics.npz'),fits=stats),f,indent=2)


if __name__ == '__main__':
    train()
