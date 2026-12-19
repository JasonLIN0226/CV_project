"""Score the selected physical actions, goals and control contrasts from the raw table."""
import json
from pathlib import Path
import numpy as np

from scripts.aggregate_results import physical_fetch_replicate as T

C,F = T.C,T.F


def run():
    r = json.loads((C.OUT/'replicate.json').read_text())
    assert r['source']==F.sha(T.__file__)
    assert r['dependencies']==[F.sha(k.__file__) for k in (T.K,T.H,T.P)]
    assert r['protocol']==F.sha(C.OUT/'replicate.md')
    b,d = T.read()
    y = b['success'].astype(int)
    # Reproduce scores by indexing the original nine-sibling launch grids.
    n = len(y)
    rng = np.random.default_rng(191223)
    ids = rng.integers(0,n,(20_000,n))
    counts = np.stack([np.bincount(q,minlength=n) for q in ids])/n
    draws = 0
    checked = 0
    before = 0
    stored = None
    raw = {}
    for length,row in r['results'].items():
        m = row['metrics']
        v = {}
        for key, decision in row['actions'].items():
            a = np.array(decision).reshape(n,9,5)
            assert a.min()>=0 and a.max()<16
            result = y[np.arange(n)[:,None,None],np.arange(9)[None,:,None],a,np.arange(5)]
            v[key] = result.mean((1,2))
            draws += a.size
        active = np.array(row['retained'])
        assert (active[:,0]<active[:,1]).all() and active.min()>=0 and active.max()<int(length)
        if stored is not None:
            assert ((active>=before) | (active[:,:,None]==stored[:,None,:]).any(2)).all()
        before, stored = int(length), active
        v['ceiling'] = (y.sum(2)>0).mean((1,2))
        v['best_common'] = y.sum(1).max(1).mean(1)/9
        v['state_gain'] = v['ceiling']-v['best_common']
        v['headroom'] = v['ceiling']-v['likelihood']
        v['noise'] = np.mean([v['noise_'+str(k)] for k in (17,29,43)],axis=0)
        v['noise_delta'] = v['noise']-v['likelihood']
        for label,k in [('mean','mean34'),('pair','causal'),('fast','fast_pair'),('recent','recent')]:
            v['over_'+label] = v['likelihood']-v[k]
        for k,u in v.items():
            np.testing.assert_allclose(u,m[k]['families'],rtol=0,atol=1.e-12)
        for s in m.values():
            u = np.array(s['families'])
            np.testing.assert_allclose(u.mean(),s['mean'],atol=1.e-12)
            np.testing.assert_allclose(np.quantile(counts@u,[.025,.975]),s['ci'],atol=1.e-12)
            checked += 1
        raw[length] = v
    for k,m in r['change'].items():
        if k in raw['80']:
            np.testing.assert_allclose(raw['80'][k]-raw['5'][k],m['families'],atol=1.e-12)
        np.testing.assert_allclose(np.quantile(counts@np.asarray(m['families']),[.025,.975]),m['ci'],atol=1.e-12)
        checked += 1
    print(draws,checked)
    report = dict(decisions=draws,intervals=checked,input_sha=F.sha(C.OUT/'replicate.json'),
                  source=F.sha(__file__),nested_retention_checks=4,primary=r['results']['80']['metrics']['headroom'])
    with (C.OUT/'replicate_checks.json').open('x') as f:
        json.dump(report,f,allow_nan=False,indent=2)


if __name__=='__main__':
    run()
