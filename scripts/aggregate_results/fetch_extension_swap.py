"""Evaluate paired interventions that change only the earlier surface evidence."""
import json
from pathlib import Path

import numpy as np

from scripts.evaluate import fetch_extension as X
from scripts.aggregate_results import physical_fetch_controls as C


def evaluate(actions, table):
    assert actions.shape == (48, 3, 3, 15)
    assert table.shape == (48, 3, 3, 16, 15)
    by_donor = np.stack([
        np.take_along_axis(table, actions[:, i:i+1, :, None], axis=3)[:, :, :, 0]
        for i in range(3)
    ], axis=2)
    own = by_donor[:, np.arange(3), np.arange(3)].astype(float)
    independent = by_donor.mean(2)
    swapped = (by_donor.sum(2)-own)/2
    a = actions[:, :, None]
    diff = (a != a.swapaxes(1, 2)).mean((1, 2, 3, 4))*1.5
    return dict(matched=own.mean((1, 2, 3)), independent=independent.mean((1, 2, 3)),
                swapped=swapped.mean((1, 2, 3)), disagreement=diff)


def main():
    d = dict(np.load(X.BUILD/'matched.npz'))
    saved = json.loads((X.OUT/'scores.json').read_text())['matched']
    for trace, recent in zip(d['trace'], d['recent']):
        X.verify_taps(trace, recent)
    assert np.all(d['probes'][..., -1] == d['probes'][:, :1, ..., -1])
    assert np.all(d['mu'][:, :, 0] == d['mu'][:, :1, 0])
    assert np.all(d['insert'].reshape(48, 3, 3) == d['insert'][:, None, :3])
    table = d['success'].reshape(48, 3, 3, 16, 15)
    results = {}
    for key in ('reactive', 'middle', 'causal', 'belief', 'full', 'recent'):
        actions = np.asarray(saved['records'][key]['actions']).reshape(48, 3, 3, 15)
        row = evaluate(actions, table)
        np.testing.assert_allclose(row['matched'], saved['scores'][key]['families'])
        assert np.all(row['independent'] <= np.array(saved['scores']['best_per_load']['families'])+1e-12)
        for k, val in row.items():
            results[key+'_'+k] = val
        results[key+'_over_independent'] = row['matched']-row['independent']
        results[key+'_over_swap'] = row['matched']-row['swapped']
        results[key+'_independent_over_reactive'] = row['independent']-saved['scores']['reactive']['families']
        np.testing.assert_allclose(results[key+'_over_swap'], results[key+'_over_independent']*1.5, atol=1e-12)
        if key in ('recent','reactive'):
            np.testing.assert_allclose(row['matched'], row['independent'])
            assert not row['disagreement'].any()
    results['causal_vs_middle_alignment'] = results['causal_over_independent']-results['middle_over_independent']
    results['full_vs_middle_alignment'] = results['full_over_independent']-results['middle_over_independent']
    estimates = C.summarize(dict(recent=results['recent_matched'], **results))
    del estimates['recent']
    for key, row in estimates.items():
        print(key, round(row['mean']*100, 2), np.round(np.array(row['ci'])*100, 2))
    with (X.OUT/'swap.json').open('x') as f:
        json.dump(dict(scores=estimates, script=X.L.sha(Path(__file__)), design=X.L.sha(X.OUT/'swap.md'),
                       source=X.L.sha(X.OUT/'scores.json')), f, allow_nan=False)


if __name__ == '__main__':
    main()
