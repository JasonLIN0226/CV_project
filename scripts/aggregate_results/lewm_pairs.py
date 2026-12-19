"""Audit the saved pair table and compute family-paired intervals."""
from functools import lru_cache
from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/lewm_pairs_20261214'
PARENT = ROOT/'runs/lewm_rate_20261214'
SEEDS = (17,29,43)
RULES = ('episode','family','fixed','fifo')
STREAMS = ('native','rate')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((OUT/name).read_text())


@lru_cache(None)
def draws(n):
    return np.random.default_rng(941).integers(n,size=(20000,n))


def stat(x):
    assert x.ndim==1 and np.isfinite(x).all()
    low,high = np.percentile(x[draws(len(x))].mean(1),[2.5,97.5])
    return dict(mean=float(x.mean()),lo=float(low),hi=float(high),families=len(x))


def report(x):
    return dict(total=stat(x.sum(-1)),shared=stat(x[:,0]),centered=stat(x[:,1]))


def parts(errors):
    e = errors.astype(np.float64).reshape(32,3,-1)
    mean = e.mean(axis=1,keepdims=True)
    return np.column_stack((np.mean(mean**2,axis=(1,2)),np.mean((e-mean)**2,axis=(1,2))))


def check_fixed(lock):
    rows = []
    for seed in SEEDS:
        path = OUT/f'schedule_{seed}.json'
        rec = read(path.name)
        assert rec['script']==sha(ROOT/'scripts/evaluate/lewm_pairs_schedule.py')
        assert rec['protocol']==sha(OUT/'protocol.md') and rec['seed']==seed
        assert sha(path)==lock['receipts'][str(seed)]
        assert rec['weights']==lock['heads'][str(seed)]
        rows.append(rec)
    for stream in STREAMS:
        risk = np.mean([v[stream]['mse'] for v in rows],axis=0)
        pairs = list(combinations(range(rows[0][stream]['positions']),2))
        assert list(pairs[int(risk.argmin())])==lock['fixed'][stream]['ordinals']
        assert sum(v[stream]['calls'] for v in rows)==lock['fixed'][stream]['calibration_calls']


def check_arrays(z,data,lock,record,old):
    total = 0
    same = {}
    for stream in STREAMS:
        agreement = []
        for i,seed in enumerate(SEEDS):
            tag = str(seed)+'_'+stream+'_'
            table = z[tag+'pair_loss']
            writes = z[tag+'writes']
            pairs = z[tag+'pair_ordinals']
            assert np.array_equal(writes,old[f'terminal_{stream}_order'])
            assert np.array_equal(pairs,list(combinations(range(writes.shape[1]),2)))
            actual = np.isfinite(table)
            n = (writes>=0).sum(1)
            assert np.array_equal(actual.sum(1),n*(n-1)//2)
            assert np.array_equal(actual,n[:,None]>pairs[:,1])
            assert int(actual.sum())==record['seeds'][str(seed)][stream]['pairs']
            total += int(actual.sum())
            split = table.reshape(32,3,-1)
            avg = split.mean(1)
            expected = np.array([row[np.isfinite(row)].mean() for row in avg])
            np.testing.assert_allclose(expected,data[stream+'_uniform'][i].sum(1),rtol=0,atol=1e-12)
            fixed = np.flatnonzero((pairs==lock['fixed'][stream]['ordinals']).all(1)).item()
            choices = dict(fixed=np.full(96,fixed),episode=table.argmin(1),family=avg.argmin(1).repeat(3),
                           fifo=np.array([np.flatnonzero(r)[-1] for r in actual]))
            agreement.append((choices['episode'].reshape(32,3)==choices['family'][::3,None]).all(1))
            for rule,idx in choices.items():
                assert np.array_equal(z[tag+rule+'_selected'],idx)
                ids = writes[np.arange(96)[:,None],pairs[idx]]
                assert np.array_equal(z[tag+rule+'_ids'],ids)
                assert (ids>=0).all()
                correct = z[tag+rule+'_errors']
                np.testing.assert_allclose(table[np.arange(96),idx],np.square(correct.astype(float)).mean(1),rtol=0,atol=1e-12)
                np.testing.assert_allclose(parts(correct),data[stream+'_'+rule][i],rtol=0,atol=1e-12)
                reversed_errors = z[tag+rule+'_cross']
                changed = np.mean([parts(arr) for arr in reversed_errors],axis=0)
                np.testing.assert_allclose(changed,data[stream+'_'+rule+'_swap'][i],rtol=0,atol=1e-12)
        same[stream] = int(np.sum(agreement))
    return dict(verified_pairs=total,identical_episode_choices_out_of_96=same)


def main():
    lock = read('fixed.json')
    check_fixed(lock)
    rec = read('evaluation.json')
    assert rec['array']==sha(OUT/'pairs.npz') and rec['fixed']==sha(OUT/'fixed.json')
    assert rec['parent']==sha(PARENT/'matched.json')
    assert rec['source']==sha(ROOT/'scripts/evaluate/lewm_pairs.py')
    assert rec['swapped']==sha(ROOT/'scripts/evaluate/lewm_rate_sibling.py')
    with np.load(OUT/'pairs.npz',allow_pickle=False) as z,np.load(PARENT/'matched.npz',allow_pickle=False) as old:
        data = {k[len('components_'):]:z[k] for k in z.files if k.startswith('components_')}
        verified = check_arrays(z,data,lock,rec,old)
    means = {k:v.mean(0) for k,v in data.items()}
    comparisons = []
    for stream in STREAMS:
        for key in ('episode','family','fixed','uniform','archive','fifo'):
            a = stream+'_'+key
            for b in ('A0','empty','mask',stream+'_archive',stream+'_uniform',stream+'_fixed',stream+'_family',stream+'_fifo'):
                if a!=b:
                    comparisons.append((a,b))
            if key in RULES:
                comparisons.extend([(a,a+'_swap'),(a+'_swap','mask')])
        comparisons.append((stream+'_episode_swap',stream+'_family_swap'))
    comparisons.extend([('rate_'+label,'native_'+label) for label in (*RULES,'archive','uniform','episode_swap','family_swap')])
    contrasts = {a+'_minus_'+b:report(means[a]-means[b]) for a,b in comparisons}
    detected = np.array(json.loads((PARENT/'matched.json').read_text())['exposure']['native']['distinct_pairs'])>0
    subgroups = {}
    for name, subset in [('newly_exposed',~detected),('already_exposed',detected)]:
        subgroups[name] = {a+'_minus_'+b:report((means[a]-means[b])[subset]) for a,b in comparisons
                           if a in ('rate_family','rate_episode','native_family','native_episode') and b in (
                               a+'_swap','mask','native_family','native_episode')}
    summary = dict(evaluation=sha(OUT/'evaluation.json'),audit=sha(Path(__file__)),verification=verified,
                   scores={name:report(v) for name,v in means.items()},paired=contrasts,exposure=subgroups)
    with (OUT/'paired.json').open('x') as f:
        f.write(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    print(verified)
    for name,values in summary['scores'].items():
        print(name,*(round(values[k]['mean'],7) for k in ('total','shared','centered')))


if __name__=='__main__':
    main()
