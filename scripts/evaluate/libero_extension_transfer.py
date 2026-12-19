"""Mass generalization and observed-response identifiability diagnostics."""
from pathlib import Path
import json

import numpy as np

from scripts.evaluate import libero_extension_score as study
from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as base

OUT = study.src.OUT
ARMS = ('recent','history','endpoints','pca')


def summaries(rows, n):
    hist, recent = study.signals(rows)
    now = study.distances(recent,n).sum(1)
    d = study.distances(hist,n).sum(1)
    pca, _ = study.stream_pca(hist,n)
    return dict(recent=now,history=now+d,pca=now+pca,
                endpoints=now+study.distances(study.endpoints(hist),n).sum(1))


def calibration(items, train, dev):
    n = 2*len(f.FIT)
    rows = []
    for i,batch in enumerate(items):
        k = train if i < len(f.FIT) else dev
        rows += batch[2*k:2*k+2]
    d = summaries(rows,n)
    outcomes = {}
    for objective, table in base.outcomes(rows).items():
        trial = {}
        for name in ARMS:
            actions = study.commands(d[name],table[:n])
            scores = study.response(table[n:],actions)
            trial[name] = scores.reshape(len(f.VAL),-1).mean(1)
        outcomes[objective] = trial
    return outcomes


def identification(items,draws):
    n = 4*len(f.FIT)
    rows = [row for batch in items for row in batch]
    d = summaries(rows,n)
    cells = np.arange(len(rows))%4
    results = {}
    for name, target in dict(mass=cells//2,friction=cells%2,combined=cells).items():
        labels = np.eye(int(target.max())+1,dtype=bool)[target]
        truth = target[n:]
        outcomes = {}
        for arm in ARMS:
            pred = study.commands(d[arm],labels[:n])
            outcomes[arm] = base.stats((pred==truth).reshape(len(f.VAL),4).mean(1),draws)
        results[name] = outcomes
    return results


def main():
    items = [study.read(seed)[0] for seed in (*f.FIT,*f.VAL)]
    draws = np.random.default_rng(65433).integers(0,len(f.VAL),(20000,len(f.VAL)))
    conditions = dict(light_light=calibration(items,0,0),light_heavy=calibration(items,0,1),
                      heavy_heavy=calibration(items,1,1))
    result = {}
    for goal in ('original_goal','precision'):
        acc = {k:row[goal] for k,row in conditions.items()}
        scores = {name:{k:base.stats(v,draws) for k,v in z.items()} for name,z in acc.items()}
        effects = {}
        for name, z in acc.items():
            effects[name+'_history_gain'] = base.stats(z['history']-z['recent'],draws)
        gaps = {k:acc['heavy_heavy'][k]-acc['light_heavy'][k] for k in ARMS}
        for key, diff in gaps.items():
            effects['recalibration_'+key] = base.stats(diff,draws)
        effects['difference_in_history_gain'] = base.stats(gaps['history']-gaps['recent'],draws)
        result[goal] = dict(scores=scores,effects=effects)
    info = identification(items,draws)
    payload = dict(source=f.sha(Path(__file__)),protocol=f.sha(OUT/'transfer_protocol.md'),
                   main=f.sha(OUT/'summary.json'), results=result,identification=info)
    with (OUT/'transfer.json').open('x') as dest:
        dest.write(json.dumps(payload,allow_nan=False,indent=2)+'\n')
    for goal, metric in result.items():
        for name, scores in metric['scores'].items():
            print(goal,name,*(round(scores[method]['points'],2) for method in ARMS))
        for k,v in metric['effects'].items():
            print(goal,k,*(round(v[x],2) for x in ('points','lo','hi')))
    for label, row in info.items():
        print(label, *(round(row[method]['points'],2) for method in ARMS))


if __name__ == '__main__':
    main()
