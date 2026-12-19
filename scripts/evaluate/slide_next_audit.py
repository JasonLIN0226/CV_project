"""Verify the physical outcomes, the lane-donor intervention and paired statistics."""

import json
from pathlib import Path

import numpy as np

from scripts.evaluate import slide_next as E


def check(label,reported,raw,weights):
    value = np.asarray(raw,dtype=float)
    np.testing.assert_allclose(reported[label]['families'],value,rtol=0,atol=1e-12)
    np.testing.assert_allclose(reported[label]['mean'],value.mean(),rtol=0,atol=1e-12)
    np.testing.assert_allclose(reported[label]['ci'],np.quantile(weights@value,[.025,.975]),rtol=0,atol=1e-12)


def main():
    physical = E.load('dev')
    tr = physical['traces']
    raw = json.loads((E.OUT/'scores.json').read_text())
    paths = [E.OUT/'scores.json',E.OUT/'gru.json',Path(__file__)]
    gru = json.loads(paths[1].read_text())
    assert gru['previous']==E.L.sha(paths[0])
    draws = np.random.default_rng(191223).integers(0,32,size=(20000,32))
    weights = np.asarray([np.bincount(d,minlength=32)/32 for d in draws])
    prior = physical['history'][:,-1,3:6]
    pose = tr[...,:16,:,3:6]
    dist = np.sqrt(np.sum((pose[..., -1,None,:]-(prior[:,None,None,None,:]+E.TARGETS))**2,-1))
    lim = physical['half'][:,None,None,None,:2]
    exit_mask = np.any(abs(pose[...,:2]-physical['table'][:,None,None,None,:2])>lim,axis=(3,4))
    exit_mask |= np.min(pose[...,2],axis=3)<.39
    truth = (dist<.05) & ~exit_mask[...,None]
    assert np.min(np.abs(dist-.05))>1e-12
    matches = np.all(tr == tr[:, :1],axis=(1,4))
    assert matches[:,:,:4].all()
    first_change = np.where(matches.all(-1),27,1+(~matches).argmax(-1))
    common = truth.sum(1).max(1).sum(1)/72
    oracle = truth.max(2).sum((1,2))/72
    no_common = (truth.sum(1).max(1)<truth.max(2).sum(1)).mean(1)
    validate = [('common',common),('state',oracle),('physics_gain',oracle-common),('no_common',no_common)]
    for key,val in validate:
        check(key,raw['scores'],val,weights)
    checked, swaps, intervals = 0,0,len(validate)
    for report in [raw,gru]:
        for k,row in report['logs'].items():
            label = k if report is raw else 'gru_'+k
            action = np.array(row['actions']).reshape(32,9,8)
            correct = truth[np.arange(32)[:,None,None],np.arange(9)[None,:,None],action,np.arange(8)]
            check(label,report['scores'],correct.mean((1,2)),weights)
            intervals += 1
            checked += correct.size
            if label in ('causal','full','recent','belief','side_fastest','side_middle') or report is gru:
                for swap in ('requested','opposite'):
                    mixed = np.zeros_like(correct,dtype=int)
                    for i,j,g in np.ndindex(32,9,8):
                        side = (g%2) ^ int(swap=='opposite')
                        donors = [3*h+j%3 if side==0 else 3*(j//3)+h for h in range(3)]
                        for donor in donors:
                            assert np.array_equal(physical['fields'][i,donor,1-side],physical['fields'][i,j,1-side])
                            mixed[i,j,g] += truth[i,j,action[i,donor,g],g]
                    changes = correct.mean((1,2))-mixed.mean((1,2))/3
                    check(label+('_swap_' if report is raw else '_')+swap,report['scores'],changes,weights)
                    swaps += correct.size*3
                    intervals += 1
    output = dict(sources={str(p.relative_to(E.L.ROOT)): E.L.sha(p) for p in paths},
                  labels=truth.size, chosen=checked, swaps=swaps, intervals=intervals,
                  earliest=int(first_change.min()), tick4_mm=float(1000*(pose[...,3,0]-prior[:,None,None,0]).max()),
                  clearance_mm=float(np.min(abs(dist-.05))*1000), ordinary_violations=int(exit_mask.sum()))
    with (E.OUT/'audit.json').open('x') as fh:
        json.dump(output,fh,indent=2)
    print(output)


if __name__=='__main__':
    main()
