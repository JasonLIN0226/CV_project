"""Independently reconstruct timing, charges and paired contrasts from saved outputs."""
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/lewm_rate_20261214'
OLD = ROOT/'runs/independent_lewm_20261212'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((OUT/name).read_text())


def verify(v, estimate):
    x = v[np.isfinite(v)]
    assert len(x)==estimate['families']
    rng = np.random.default_rng(941)
    resampled = rng.choice(x,size=(20000,len(x)),replace=True)
    calc = np.r_[x.mean(),np.percentile(resampled.mean(1),[2.5,97.5])]
    stored = [estimate[k] for k in ('mean','lo','hi')]
    np.testing.assert_allclose(calc,stored,atol=1e-12,rtol=0)


def timing(values, clock, native):
    key = 'native' if native else 'rate'
    t = values['clock']-(5 if clock=='ordinary' else 0)
    ids = values[f'{clock}_{key}_order']
    selected = values[f'{clock}_{key}_diverse']
    count = []
    for i,u in enumerate(t.tolist()):
        ring = []
        writes = []
        for j in range(u+1):
            if j%5==u%5:
                if len(ring)==3:
                    writes.append(ring.pop(0))
                ring.append(j)
            elif not native:
                writes.append(j)
        assert ring==[u-10,u-5,u]
        assert writes==ids[i,ids[i]>=0].tolist()
        assert len(set(selected[i]))==2 and set(selected[i]).issubset(writes)
        count.append(len(writes))
    for name, slots in (('full',ids),('diverse',selected)):
        donors = values[f'{clock}_{key}_{name}_donor']
        for i,j in enumerate(donors):
            if j<0:
                assert all(w//3==i//3 or t[w]<t[i]-min(slots[i,slots[i]>=0]) for w in range(len(ids)))
                continue
            assert i//3!=j//3
            use = slots[i,slots[i]>=0]
            assert set(t[j]-(t[i]-use)).issubset(set(ids[j,ids[j]>=0]))
    return dict(writes=sum(count),overflows=sum(v-2 for v in count),range=[min(count),max(count)],
                uniform_rows=sum(v*(v-1)//2 for v in count))


def check_main(mode):
    report = read(mode+'.json')
    assert report['array']==sha(OUT/(mode+'.npz'))
    assert report['protocol']==sha(OUT/'protocol.md')
    assert report['utilities']==sha(ROOT/'scripts/train_scorer/lewm_rate.py')
    assert report['source']==sha(ROOT/'scripts/evaluate/lewm_rate.py')
    assert report['early_rgb']==[3]*32
    with np.load(OUT/(mode+'.npz'),allow_pickle=False) as arr:
        info = {}
        checked = 0
        ncalls = 0
        for c in ('ordinary','terminal'):
            stats = report['results'][c]
            info[c] = {}
            means = {}
            for k,estimate in stats['scores'].items():
                z = arr[c+'_score_'+k]
                assert z.shape==(3,96)
                mean = z.reshape(3,32,3).mean(axis=(0,2))
                verify(mean,estimate)
                means[k] = mean
                checked += 1
                if k.endswith('uniform'):
                    continue
                terms = arr[c+'_components_'+k]
                np.testing.assert_allclose(terms.sum(2),z.reshape(3,32,3).mean(2),atol=1e-12,rtol=0,equal_nan=True)
            means['1.05A0'] = 1.05*means['A0']
            for label,estimate in stats['effects'].items():
                a,b = label.split('_minus_')
                verify(means[a]-means[b],estimate)
                checked += 1
            for native in (True,False):
                key = 'native' if native else 'rate'
                counts = timing(arr,c,native)
                assert counts['uniform_rows']==report['counts'][c][key+'_uniform']
                info[c][key] = counts
            ncalls += sum(report['counts'][c].values())*3
        result = dict(cadence=info,adapter_eval_rows=ncalls,adapter_latency_rows=55*4*3,
                      checked_intervals=checked)
    return result


def main():
    study = {k:check_main(k) for k in ('archived','matched')}
    assert study['archived']==study['matched']
    studies = read('sibling.json')
    assert studies['data']==sha(OUT/'sibling.npz')
    assert studies['script']==sha(ROOT/'scripts/evaluate/lewm_rate_sibling.py')
    n = 0
    with np.load(OUT/'sibling.npz',allow_pickle=False) as arr:
        for mode in study:
            assert studies[mode]['main']==sha(OUT/(mode+'.json'))
            for method, metrics in studies[mode]['results'].items():
                for k,estimate in metrics.items():
                    verify(arr[mode+'_'+method+'_'+k].mean(0),estimate['all'])
                    n += 1
    encoded = [read(f'part_{part}.json') for part in range(5)]
    for part in encoded:
        assert part['protocol']==sha(OUT/'protocol.md')
        assert part['source']==sha(ROOT/'scripts/prepare_data/lewm_rate.py')
    same_init = []
    for seed in (17,29,43):
        fit = read(f'fit_{seed}.json')
        assert fit['protocol']==sha(OUT/'protocol.md') and fit['source']==sha(ROOT/'scripts/train_scorer/lewm_rate.py')
        assert fit['updates_each']==4080 and fit['examples_each']==259200
        assert fit['parts']==[sha(OUT/f'part_{p}.json') for p in range(4)]
        assert fit['final']==read('matched.json')['heads'][str(seed)]
        init = json.loads((OLD/f'native_fit_{seed}.json').read_text())['adapters']['init']
        same_init.append(fit['init']==init)
    charges = {}
    for name, rows in [('train',encoded[:4]),('dev',encoded[4:])]:
        charges[name] = {k:sum(x[k] for x in rows) for k in ('n','native_observations','native_target_encodings',
                         'native_cached_forecasts','extra_encodings','encoder_batches','encoder_seconds')}
    record = dict(status='pass',source=sha(Path(__file__)),main=study,extra_intervals=n,
                  encoding=charges,matched_prior_initialization=same_init,training_adapter_rows=259200*9)
    with (OUT/'verification.json').open('x') as out:
        out.write(json.dumps(record,indent=2)+'\n')
    print(record)


if __name__=='__main__':
    main()
