"""Replay calibration-dependent dispatch and resolution screens on local physics banks."""
import json
from pathlib import Path
import numpy as np

from scripts.aggregate_results import physical_fetch_variable as V
from scripts.aggregate_results import physical_fetch_resolution as R

D, C = V.D, V.C
F = C.F


def check(receipt, key, value):
    np.testing.assert_allclose(receipt[key]['families'], value, atol=1.e-12, rtol=0)


def verify_dispatch(a, b, path):
    z = json.loads(path.read_text())
    parts = path.stem.split('_')
    tol = int(parts[-1])
    variable = parts[0]=='variable'
    assert z['protocol']==F.sha(C.OUT/(parts[0]+'.md'))
    assert z['source']==F.sha(V.__file__ if variable else D.__file__)
    if variable:
        x, y = V.order(a, b, False, tol, parts[1])
        m = V.Variable(a, tol, parts[1])
    else:
        x, y = D.order(b, False, int(parts[1]), tol)
        m = D.Model(a, int(parts[1]), tol)
    v = z['metrics']
    count = 0
    for k, item in z['logs'].items():
        p = np.asarray(item['actions'])
        records = np.asarray(item['records'], dtype=np.uint8)
        check(v, k, D.metrics(y, p))
        count += p.size
        if k in ('stream', 'scalar', 'cdf'):
            assert records.max()<4
            np.testing.assert_array_equal(m.joint(records+(37 if k=='cdf' else 33)).argmax(1), p)
        else:
            h = x.repeat(5, axis=0) if k.startswith('early_') else x
            assert (records[:, :, None] == h[:, None]).any(2).all()
            assert k=='full' or records.shape[1]<=2
            act = m.predict(records).argmax(1)
            if k.startswith('early_'):
                act = act[np.arange(len(act)), np.arange(len(act))%5].reshape(-1, 5)
            np.testing.assert_array_equal(p, act)
    out = dict(decisions=count)
    for label in ('late','early'):
        eligible = [k for k in z['logs'] if k!='full' and (not k.startswith(('late_', 'early_')) or
                    (k.startswith(label+'_') and k.split('_')[1] not in ['pool','value']))]
        best = max(eligible, key=lambda k:v[k]['mean'])
        ref = z['candidates'][label][0]
        def t(k):
            return np.array(v[k]['families'])
        data = dict(recent=t('recent'), full=t('full'), simple=t(best), reference=t(ref),
                    gap=t(ref)-t(best), history=t('full')-t('recent'),
                    excess=t(ref)-.7*t('full')-.3*t('recent'))
        out[label] = dict(simple=best, reference=ref, metrics=C.summarize(data))
    return out


def verify_resolution(a,b,path):
    z = json.loads(path.read_text())
    assert z['protocol']==F.sha(C.OUT/'resolution.md')
    assert z['code']==F.sha(R.__file__)
    r = z['record']
    x, y, _ = R.inputs(a, b, False, r['records'], r['quantile'], r['tolerance'])
    n = 0
    for k,p in r['decisions'].items():
        check(r['metrics'], k, D.metrics(y, np.asarray(p)))
        n += np.size(p)
    return dict(decisions=n, gap=r['metrics']['reference_gap'], best=r['best'])


if __name__=='__main__':
    a, b = (C.load('patches', split) for split in ('train','dev'))
    out = {}
    for tag, fn in [('dispatch', verify_dispatch), ('variable', verify_dispatch), ('resolution', verify_resolution)]:
        paths = sorted(C.OUT.glob(tag+'_*.json'))
        out[tag] = {path.stem:fn(a,b,path) for path in paths}
        print(tag, len(paths), sum(row['decisions'] for row in out[tag].values()))
    with (C.OUT/'recheck.json').open('x') as f:
        json.dump(dict(results=out, source=F.sha(__file__)), f, allow_nan=False)
