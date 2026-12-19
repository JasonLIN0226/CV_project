"""Independent outcome and uncertainty check for observed and matched tracks."""

import json
from pathlib import Path

import numpy as np

from scripts.evaluate import fetch_extension as X

OUT = X.OUT


def check(split, report, bank, initial):
    motion = bank['trace']
    end = motion[..., -1, 3:6]
    target = initial[:, :, None, None, 3:6] + X.S.GOALS
    errors = np.sqrt(((end[..., None, :]-target)**2).sum(-1))
    np.testing.assert_allclose(errors, bank['distance'], atol=1e-12, rtol=0)
    assert np.all(np.abs(errors - .05) > 1e-12)
    outcomes = (errors < .05) & ~bank['violation'][..., None]
    assert np.array_equal(outcomes, bank['success'])
    assert np.allclose((motion[..., -1]**2).sum(-1), bank['effort'])
    results, n = {}, 0
    for key, detail in report['records'].items():
        actions = np.asarray(detail['actions']).reshape(48, 9, 15)
        idx = np.arange(48)[:, None, None], np.arange(9)[None, :, None], actions
        selected = outcomes[(*idx, np.arange(15))]
        results[key] = selected.mean((1, 2))
        assert bank['violation'][idx].sum() == detail['violations']
        assert np.isclose(errors[(*idx, np.arange(15))].mean()*1000, detail['mean_distance_mm'])
        assert np.isclose(bank['effort'][idx].mean(), detail['effort'])
        if key != 'full' and key != 'full_no_feedback':
            assert detail['persistent_bytes'] <= 2
        n += actions.size
    ceiling = outcomes.any(2)
    results['ceiling'] = ceiling.mean((1, 2))
    baseline = report['baseline']
    results['history_gain'] = results['full']-results[baseline]
    results['causal_gain'] = results['causal']-results[baseline]
    results['lead'] = results['causal']-results[report['best']]
    if split == 'matched':
        verified = np.zeros((48, 3, 15))
        changed = np.zeros_like(verified)
        for i in range(48):
            for load in range(3):
                obs = motion[i, load::3, :, :X.TICKS, :6]
                assert np.all(obs == obs[:1, :1])
                sibling = outcomes[i, load::3]
                verified[i, load] = sibling.sum(0).max(0)/3
                shared = (sibling == ceiling[i, load::3, None]).all(0).any(0)
                changed[i, load] = ~shared
        results['best_per_load'] = verified.mean((1, 2))
        results['track_gain'] = results['ceiling']-results['best_per_load']
        results['track_no_common'] = changed.mean((1, 2))
    rng = np.random.default_rng(191223)
    weights = np.asarray([np.bincount(sample, minlength=48)/48 for sample in rng.integers(48, size=(20000, 48))])
    for k, v in results.items():
        saved = report['scores'][k]
        np.testing.assert_allclose(saved['families'], v, atol=1e-12, rtol=0)
        np.testing.assert_allclose(saved['mean'], v.mean(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(saved['ci'], np.quantile(weights @ v, [.025, .975]), atol=1e-12, rtol=0)
    return dict(selections=n, paired_intervals=len(results), labels=outcomes.size,
                min_mm_to_threshold=float(abs(errors-.05).min()*1e3))


def main():
    data = json.loads((OUT/'scores.json').read_text())
    matched = dict(np.load(X.BUILD/'matched.npz'))
    out = {'matched': check('matched', data['matched'], matched, matched['recent']),
           'original': check('original', data['original'], X.original(), X.S.source('dev')['recent']),
           'source': X.L.sha(Path(__file__)), 'scores': X.L.sha(OUT/'scores.json')}
    print(out)
    with (OUT/'audit.json').open('x') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
