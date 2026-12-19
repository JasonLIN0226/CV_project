"""Calculate the fixture-aware best action under fixed byte encodings."""

import json
from pathlib import Path

import numpy as np

from scripts.evaluate import slide_next_follow as F

S, L, OUT = F.S, F.L, F.OUT


def ideal(truth, mem):
    assert mem.shape[:2] == truth.shape[:2]
    size, oracle = [], []
    for y, x in zip(truth, mem):
        classes = {}
        for i, key in enumerate(x):
            classes.setdefault(tuple(key),[]).append(i)
        total = 0
        for ids in classes.values():
            candidates = y[ids].sum(0)
            total += candidates.max(0).sum()
        size.append(len(classes))
        oracle.append(total/(len(x)*truth.shape[-1]))
    return np.asarray(oracle), np.asarray(size)


def measure(test, report):
    results = {}
    truth = test['y']
    for key in ('recent','full','causal','side_middle','fifo','belief','gru_17','gru_29','gru_43'):
        mem = np.asarray(report['logs'][key]['memory'], np.uint8)
        if key in ('causal','side_middle','fifo'):
            mem = np.sort(mem,axis=1)
        if key!='full':
            assert mem.shape[1]<=2
        bound, count = ideal(truth,mem.reshape(32,9,-1))
        actual = np.array(report['scores'][key]['families'])
        assert np.all(bound >= actual-1e-10)
        results[key] = dict(bound=bound,classes=count.astype(float),deployed=actual)
    results['gru'] = {k:np.mean([results[f'gru_{j}'][k] for j in S.SEEDS],axis=0)
                      for k in results['gru_17']}
    np.testing.assert_allclose(results['recent']['bound'],report['scores']['common']['families'])
    for key, row in results.items():
        row['unread'] = row['bound']-row['deployed']
        row['storage'] = results['full']['bound']-row['bound']
        assert np.all(row['storage']>=-1e-10)
        print(key, round(row['classes'].mean(),2), S.rates({k:v for k,v in row.items() if k!='classes'}))
    return {k:S.bootstrap(v) for k,v in results.items()}


def main():
    files = [OUT/k for k in ('scores.json','gru.json','diagonal_scores.json','decoder.md')]
    original,gru,diagonal = [json.loads(p.read_text()) for p in files[:3]]
    for key,val in gru['logs'].items():
        original['logs']['gru_'+key] = val
    original['scores'].update(gru['scores'])
    report = dict(straight=measure(S.data('dev'),original),
                  diagonal=measure(F.data('dev'),diagonal['recalibrated']),
                  sources={str(p.relative_to(L.ROOT)):L.sha(p) for p in [*files,Path(__file__)]})
    with (OUT/'decoder.json').open('x') as fh:
        json.dump(report,fh,allow_nan=False)


if __name__=='__main__':
    main()
