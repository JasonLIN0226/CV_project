"""Pair ceilings by calibration duration and the ability to observe responses."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import fetch_extension as F

X, L = F.X, F.L


def bounds(outcomes, x):
    cases = outcomes.reshape(-1, 9, outcomes.shape[1], 15).mean(3)
    tokens = x.reshape(-1, 9, x.shape[1])
    assert np.all(tokens//16 == tokens[:, :1]//16)
    result = dict(schedule=cases.mean(1).max(1), state=cases.max(2).mean(1))
    history, groups = [], []
    for panel, stream in zip(cases, tokens):
        _, inverse = np.unique(stream, axis=0, return_inverse=True)
        rows = [panel[inverse == j] for j in range(int(inverse.max()+1))]
        history.append(sum(g.sum(0).max() for g in rows)/9)
        groups.append(len(rows))
    result['history'] = np.array(history)
    assert np.all(result['history']+1e-12 >= result['schedule'])
    assert np.all(result['history'] <= result['state']+1e-12)
    return result, groups


def main():
    start = perf_counter()
    freeze = json.loads((F.OUT / 'calibration.json').read_text())
    assert freeze['inputs'] == F.hashes()
    a, obs = F.training()
    model = F.Decoder(a, obs['y'], freeze['selected'])
    current = dict(np.load(F.BUILD/'matched.npz'))
    source = F.S.source('dev')
    np.testing.assert_array_equal(source['seed'], current['seed'])
    current['sequence'] = source['sequence']
    recent, y = F.physical(current, current, True)
    d = F.fit.neighbor_distance(obs['recent'], recent, 'response_motion')
    x = F.writes(a, current)
    def achieved(records):
        return F.rates(y, model.predict(records, d).argmax(1))
    all_outcomes = np.stack([achieved(x[:, pair]) for pair in F.PAIRS], 1)
    results = {}
    for n in range(2, 9):
        prefix = x[:, :n]
        rows = F.PAIRS[:, 1] < n
        values, groups = bounds(all_outcomes[:, rows], prefix)
        idx = F.C.select_by(-np.abs(prefix.astype(int)//16-8))
        values['middle'] = F.family(achieved(np.take_along_axis(prefix, idx, 1)))
        values['causal'] = F.family(achieved(F.project(model, prefix)))
        values['full'] = F.family(achieved(prefix))
        for left, right in [('schedule','middle'), ('history','middle'), ('state','middle'),
                            ('causal','middle'), ('history','schedule'), ('state','history')]:
            values[left+'_over_'+right] = values[left]-values[right]
        assert np.all(values['causal'] <= values['history']+1e-12)
        assert np.all(values['middle'] <= values['schedule']+1e-12)
        scores = F.C.summarize(dict(recent=values['middle'], **values))
        del scores['recent']
        results[n] = dict(group_counts=groups, scores=scores)
        print(n, round(np.mean(groups),2), {k:round(v['mean']*100,2) for k,v in scores.items()})
    check = json.loads((F.OUT/'scores.json').read_text())['matched']['scores']
    for key in ('middle','full','causal','state'):
        saved = check['privileged_pair' if key == 'state' else key]
        np.testing.assert_allclose(results[8]['scores'][key]['families'], saved['families'], atol=1e-12)
    with (F.OUT / 'bounds.json').open('x') as f:
        json.dump(dict(prefixes=results, source=L.sha(Path(__file__)), design=L.sha(F.OUT/'bounds.md'),
                       inputs=L.sha(F.OUT/'scores.json'), seconds=perf_counter()-start), f, allow_nan=False)


if __name__ == '__main__':
    main()
