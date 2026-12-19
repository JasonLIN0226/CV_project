"""Matched survival interventions on the training or separate development panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.train_scorer.optimization_pusht_warm import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--development',action='store_true')
    args=parser.parse_args()
    label='development' if args.development else '24'
    size=32 if args.development else 24
    name='survival_development' if args.development else 'survival'
    desc=('This follow-up uses all 32 reused development families. It is exploratory and separate from the initial training panel. '
          if args.development else 'The panel contains the first 24 training families. ')
    report={}
    text=['# Does keeping evidence now depend on future deletion decisions?','',
          'These are interventions on previously fitted exact-DP policies. The latest cue is forced in or out. '
          'Later decisions mix the original policy with a version forbidden to drop this item. '
          'The same histories are held fixed across protection strengths. No retraining or extra information enters the deployed method.','',
          desc+'Both variants include all siblings and three fixed reader–actor seed pairs. '
          'Paired percentile intervals (20,000 family draws) describe this panel only. A one-slot reader and selector are tested without resizing their learned weights. '
          'Shorter horizons score the actual forecasts at the earlier query, so timing also changes the target.','',
          'Positive final benefit means forcing the cue in improved the terminal prediction. A positive early penalty means it worsened earlier predictions. '
          'Mixed gain is half the difference. Survival tracks the specific final marked observation.','']
    for version in ('v5b','v5c'):
        for objective in ('dense','terminal'):
            for k in (2,1):
                records=[json.loads((args.out/version/f'reader_{s}'/f'actor_{s}'/
                                     f'intervention_legacy_{objective}_k{k}_{label}.json').read_text()) for s in (17,29,43)]
                base=records[0]
                assert all(r['ids']==base['ids'] and r['family']==base['family'] and r['delay']==base['delay'] for r in records)
                family=np.asarray(base['family'])
                assert len(family)==size*3 and len(np.unique(family))==size
                assert np.all(np.unique(family,return_counts=True)[1]==3)
                raw=np.stack([r['effects'] for r in records])
                assert raw.shape==(3,3*size,2,5,4,3) and np.isfinite(raw).all()
                gains=(raw[...,0]-raw[...,1])/2
                full=np.concatenate((raw,gains[...,None]),-1)
                ids=np.unique(family)
                y=np.stack([full[:,family==f].mean((0,1)) for f in ids])
                rng=np.random.default_rng(20261212)
                draws=rng.integers(0,len(y),(20000,len(y)))
                def ci(x):
                    means=np.concatenate([x[batch].mean(1) for batch in np.array_split(draws,40)])
                    low,high=np.quantile(means,[.025,.975],axis=0)
                    return np.stack([x.mean(0),low,high],-1)
                key=f'{version}_{objective}_{k}'
                effect=ci(y)
                contrast=ci(y[:,:,-1]-y[:,:,0])
                report[key]=dict(estimates=effect.tolist(),change=contrast.tolist(),ids=ids.tolist(),
                                 by_seed=full.mean(1).tolist(),by_family=y.tolist(),horizons=base['horizons'],
                                 lambdas=base['lambdas'],pools=base['pools'],columns=base['columns']+['mixed_gain'])
                text+=['## '+version+' · '+('mixed' if objective=='dense' else 'terminal')+f' policy · {k} slot'+('s' if k==2 else ''),'',
                       '| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |',
                       '|---|---:|---:|---:|---:|---:|']
                def fmt(v):
                    return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
                for p,pool in enumerate(base['pools']):
                    for j,lam in enumerate(base['lambdas']):
                        v=effect[p,j,-1]
                        text.append(f'| {pool} | {lam:.2f} | {v[2,0]:.4f} | {v[0,0]:+.4f} | {v[1,0]:+.4f} | {fmt(v[3])} |')
                text+=['','Change in mixed gain under full protection versus no protection for naturally visited pools.','',
                       '| Remaining decisions | Difference [95% interval] |','|---|---:|']
                for j,horizon in enumerate(base['horizons']):
                    text.append(f'| {horizon or "Full"} | {fmt(contrast[1,j,3])} |')
                text+=['']
    write_json(args.out/(name+'.json'),report)
    (args.out/(name+'.md')).write_text('\n'.join(text)+'\n')
    print('\n'.join(text[:23]))


if __name__=='__main__':
    main()
