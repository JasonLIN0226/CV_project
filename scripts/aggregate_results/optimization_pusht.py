"""Paired development estimates. The physical family, never a sibling or seed, is the unit."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.train_scorer.optimization_pusht_warm import write_json


SEEDS = (17, 29, 43)
ARMS = ('B0', 'B1', 'B2', 'B3', 'B4')
PAIRS = [('B2','B1'), ('B3','B1'), ('B4','B2'), ('B4','B3'), ('B3','B0'), ('B4','B0')]
METRICS = ('final', 'early', 'mixed', 'retention', 'stochastic_final', 'abs_gap', 'common_one', 'common_point_three', 'common_point_one')


def metrics(arr):
    hard = arr[:, -1, :]
    return np.stack([hard[:,0], hard[:,1], hard[:,:2].mean(-1), hard[:,2], arr[:,0,0],
                     np.abs(arr[:,0,0]-hard[:,0]), *[arr[:,k,0] for k in (1,2,3)]], -1)


def summarize(path, readers, objective):
    grid = []
    individual = []
    family = ids = system = None
    for r in readers:
        for a in SEEDS:
            root = path/f'reader_{r}'/f'actor_{a}'
            reports = {key:json.loads((root/f'{key}_{objective}.json').read_text()) for key in ARMS[1:]}
            baseline = reports['B1']
            if family is None:
                family = np.asarray(baseline['family'])
                ids = baseline['ids']
                system = (baseline['gpu'],baseline['torch'],baseline['cuda'])
            teacher = json.loads((root/f'warm_{objective}.json').read_text())
            for key, rec in reports.items():
                if not (rec['complete'] and rec['reader']==r and rec['actor']==a
                        and rec['ids']==ids and rec['family']==family.tolist()
                        and rec['reader_sha256']==teacher['reader_sha256'] and len(rec['history'])==31
                        and rec['metadata']['arm']==key and rec['metadata']['objective']==objective
                        and system==(rec['gpu'],rec['torch'],rec['cuda'])):
                    raise ValueError(f'Mismatched receipt at {root} {key}')
                if key in ('B3','B4') and rec['metadata']['teacher']!=teacher['sha256']:
                    raise ValueError('Different warm starts')
            for x,y in [('B1','B2'),('B3','B4')]:
                np.testing.assert_allclose(reports[x]['history'][0]['episodes'],
                                           reports[y]['history'][0]['episodes'],rtol=2e-5,atol=2e-5)
            arr = [reports['B3']['history'][0]['episodes']] + [reports[k]['final'] for k in ARMS[1:]]
            if np.asarray(arr).shape != (5,96,5,3) or not np.isfinite(arr).all():
                raise ValueError(f'Invalid outputs at {root}')
            arm_values = np.stack([metrics(np.asarray(entry)) for entry in arr])
            grid.append(arm_values)
            for i, arm in enumerate(ARMS):
                individual.append(dict(reader=r,actor=a,arm=arm,**dict(zip(METRICS,arm_values[i].mean(0))),
                                       train_seconds=0 if i==0 else reports[arm]['seconds'],
                                       teacher_cpu_seconds=teacher['seconds'] if arm in ('B0','B3','B4') else 0,
                                       teacher_updates=teacher['updates'] if arm in ('B0','B3','B4') else 0))
    labels, counts = np.unique(family, return_counts=True)
    assert len(labels)==32 and np.all(counts==3)
    fam = np.stack([np.mean(grid,axis=0)[:,family==k].mean(1) for k in labels])
    draws = np.random.default_rng(20261212).integers(0,len(labels),(20000,len(labels)))
    def estimate(block):
        low, high = np.quantile(block[draws].mean(1),(.025,.975),axis=0)
        return {k:[float(x),float(l),float(h)] for k,x,l,h in zip(METRICS,block.mean(0),low,high)}
    result = {a: estimate(fam[:,j]) for j,a in enumerate(ARMS)}
    for a,b in PAIRS:
        result[a+'-'+b] = estimate(fam[:,ARMS.index(a)]-fam[:,ARMS.index(b)])
    return dict(hardware=system, summary=result, seeds=individual, families=labels.tolist(),
                by_family=fam.tolist(),columns=METRICS, arms=ARMS)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    readers=SEEDS if args.full else (17,)
    label='cross' if args.full else 'first'
    lines=['# PushT warm starts and temperature','',
           'Development families only. Reader seeds '+', '.join(map(str,readers))+' and selector seeds 17, 29 and 43. '
           'Intervals use 20,000 paired family resamples conditional on the fitted seeds. They are marginal intervals for separate comparisons. '
           'B0 uses the fixed-survivor teacher checkpoint. B1 and B2 start randomly. B3 and B4 start from B0. '
           'B2 and B4 cool during optimization. Results use the last epoch.','',
           'These comparisons match downstream updates. The separate teacher training cost is included per seed in the machine-readable file. '
           'The gap is the mean absolute difference between exact stochastic and greedy final errors within episode.','']
    tables={}
    for variant in ('v5b','v5c'):
        for obj in ('terminal','dense'):
            title=variant+' '+('terminal' if obj=='terminal' else 'mixed')
            table=summarize(args.out/variant,readers,obj)
            tables[title]=table
            s=table['summary']
            lines += ['## '+title,'','| Arm | Greedy final | Early | Mixed | Cue | Stochastic final | Gap |',
                      '|---|---:|---:|---:|---:|---:|---:|']
            for k in ARMS:
                lines.append('| '+k+' | '+' | '.join(f'{s[k][m][0]:.4f}' for m in METRICS[:6])+' |')
            lines += ['','| Contrast | Greedy final MSE change [95% interval] | Cue rate change [95% interval] |',
                      '|---|---:|---:|']
            for a,b in PAIRS:
                diff=s[a+'-'+b]
                fmt=lambda v: f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
                lines.append(f'| {a} − {b} | '+fmt(diff['final'])+' | '+fmt(diff['retention'])+' |')
            lines.append('')
    assert len({t['hardware'] for t in tables.values()})==1
    write_json(args.out/f'{label}.json',tables)
    (args.out/f'{label}.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    main()
