"""Independent outcome and transfer checks for the material-divider intervention."""

import json
from pathlib import Path
import numpy as np

from scripts.evaluate import slide_next as E
from scripts.evaluate import slide_next_diagonal as D
from scripts.evaluate import slide_next_audit as A

L,OUT = E.L,E.OUT


def main():
    origin = E.load('dev')
    bank = D.load('dev')
    report = json.loads((OUT/'diagonal_scores.json').read_text())
    assert all(L.sha(k)==v for k,v in report['inputs'].items())
    np.testing.assert_array_equal(origin['traces'][...,:4,:], bank['traces'][...,:4,:])
    for k in ('fields','history','state','ids','seed'):
        np.testing.assert_array_equal(origin[k],bank[k])
    pos = bank['traces'][:,:,:16,:,3:6]
    targets = bank['history'][:,None,None,-1,None,3:6]+E.TARGETS
    delta = np.sqrt(np.square(pos[:,:,:,-1,None]-targets).sum(-1))
    assert np.all(abs(delta-.05)>1e-12)
    limits = bank['half'][:,None,None,None,:2]
    outside = np.abs(pos[...,:2]-bank['table'][:,None,None,None,:2]) > limits
    failed = outside.any((3,4)) | (pos[...,2].min(-1)<.39)
    y = (delta<.05) & ~failed[...,None]
    draws = np.random.default_rng(191223).integers(0,32,size=(20000,32))
    weights = np.asarray([np.bincount(d,minlength=32)/32 for d in draws])
    actions, comparisons = 0,0
    for variant in ('frozen','recalibrated'):
        results = report[variant]
        check = lambda key,val: A.check(key,results['scores'],val,weights)
        check('common',y.sum(1).max(1).sum(1)/72)
        check('state',y.any(2).sum((1,2))/72)
        comparisons += 2
        for key,row in results['logs'].items():
            ids = np.array(row['actions']).reshape(32,9,8)
            idx = np.arange(32)[:,None,None],np.arange(9)[None,:,None],ids
            observed = y[(*idx,np.arange(8))]
            check(key,observed.mean((1,2)))
            if key not in ('full',):
                assert row['bytes']<=2
            comparisons += 1
            actions += ids.size
            if key in ('full','causal','side_middle','belief','recent'):
                for kind in ('opposite','requested'):
                    count = np.zeros((32,9,8))
                    changed = np.zeros_like(count)
                    for r,j,g in np.ndindex(count.shape):
                        side = g%2 if kind=='requested' else 1-g%2
                        donor = [3*h+j%3 if side==0 else 3*(j//3)+h for h in range(3)]
                        count[r,j,g] = y[r,j,ids[r,donor,g],g].mean()
                        changed[r,j,g] = np.sum(ids[r,donor,g]!=ids[r,j,g])/2
                    check(key+'_swap_'+kind,(observed-count).mean((1,2)))
                    check(key+'_'+kind+'_changed',changed.mean((1,2)))
                    comparisons += 2
    result = dict(source=L.sha(Path(__file__)), scores=L.sha(OUT/'diagonal_scores.json'),
                  equal_prefixes=int(np.prod(bank['traces'].shape[:3])), branches=y.size, actions=actions,
                  estimates=comparisons,violations=int(failed.sum()))
    with (OUT/'diagonal_audit.json').open('x') as file:
        json.dump(result,file)
    print(result)


if __name__ == '__main__':
    main()
