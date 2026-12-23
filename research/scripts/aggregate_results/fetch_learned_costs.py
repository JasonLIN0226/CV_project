"""Pickup training costs under the explicitly amended development criterion."""
import json
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np

from scripts.aggregate_results import fetch_pairing_costs as old
from scripts.aggregate_results import fetch_pairing_threshold as threshold


ROOT = Path(__file__).resolve().parents[2]
TAG = 'fetch_learned_20261219'
DATA = old.BASE / 'pickup.npz'
SOURCE_SHA = 'b729288fc01f184a40b5016e9e62e212f9f61263ae6b556e72cd362b7e792aed'
ARCHIVE = ROOT / 'build' / TAG / 'costs.npz'
RECEIPT = ROOT / 'runs' / TAG / 'costs.json'
LOSSES = ('regret', 'mse', 'imitation', 'rank')


def qualification():
    assert old.sha(DATA) == SOURCE_SHA
    previous = old.gate('pickup')
    extra = threshold.audit('pickup')
    assert extra['sha256'] == SOURCE_SHA and extra['fixture_count'] == 64
    panel = json.loads((old.OUT / 'pickup_panel.json').read_text())
    scores = panel['fixture_means']
    ref = np.array(scores['ref'])
    margins = {key: old.paired(ref - np.asarray(scores[key])) for key in panel['controls']}
    recurrent = [json.loads((old.OUT / f'pickup_gru{s}.json').read_text())['fixture_means']
                 for s in old.GRU_SEEDS]
    margins['gru'] = old.paired(ref - np.mean(recurrent, axis=0))
    for key in ('coverage', 'peak', 'utility'):
        pp = extra['paired_reference_minus_control_pp'][key]
        margins[f'threshold_{key}'] = (np.array(pp) / 100).tolist()
    best = min(margins, key=lambda key: margins[key][0])
    lead = margins[best]
    eligible = previous['history'][0] >= .15 and previous['recovery'] >= .70 and lead[0] > 0
    if not eligible:
        raise ValueError('Pickup did not pass the amended development criterion')
    return dict(source='Original 64-fixture pickup development panel and threshold audit only.',
                scope='Training authorized under positive point lead. Not a confirmed superiority claim.',
                units='fraction', original_gate=previous, amended_eligible=eligible,
                history_floor=.15, recovery_floor=.70, lead_strictly_above=0,
                closest_competitor=best, weakest_lead=lead,
                all_development_leads=margins, controls=len(margins))


def brute_rank(q, y):
    row, win = np.nonzero(y)
    positive = q[row, win, None]
    negatives = y[row] == 0
    tied = np.count_nonzero((q[row] == positive) & negatives, axis=1)
    greater = np.count_nonzero((q[row] > positive) & negatives, axis=1)
    numerator = np.bincount(row, weights=greater + .5*tied, minlength=len(q))
    wins = y.sum(1).astype(np.int64)
    count = wins * (y.shape[1] - wins)
    result = np.divide(numerator, count, out=np.zeros(len(q)), where=count > 0)
    return result, int(tied.sum()), int(count.sum())


def rank_checks():
    q = np.array([[0., .5, .5, 1.]]*6)
    y = np.array([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0]*4, [1]*4, [0, 1, 1, 0]], np.uint8)
    expected = np.array([.5, 0., 1., 0., 0., .5])
    np.testing.assert_allclose(old.rank(q, y), expected)
    np.testing.assert_allclose(brute_rank(q, y)[0], expected)


def summary(cost):
    upper = cost[:, *np.triu_indices(16, 1)]
    assert np.isfinite(upper).all() and (upper >= 0).all() and (upper <= 1).all()
    assert not np.any(np.tril(cost))
    return dict(mean=float(upper.mean(dtype=float)), std=float(upper.std(dtype=float)),
                min=float(upper.min()), max=float(upper.max()),
                quartiles=np.quantile(upper, [.25, .50, .75]).tolist(),
                zero_fraction=float(np.mean(upper == 0)),
                constant_inventory_count=int(np.count_nonzero(np.ptp(upper, axis=1) == 0)))


def run():
    if ARCHIVE.exists() or RECEIPT.exists():
        raise FileExistsError('Refusing to replace existing training inputs or receipt')
    start, cpu = perf_counter(), process_time()
    gate = qualification()
    rank_checks()
    with np.load(DATA, allow_pickle=False) as data:
        x, y, c, t = data['xt'], data['yt'][..., 0], data['c'], data['t']
    assert x.dtype == np.uint8 and x.shape == (48*48, 16)
    assert y.shape == (len(x), 64) and np.isin(y, [0, 1]).all()
    assert c.shape == (16, 2) and t.shape == (17, 17, 1)
    assert np.isfinite(c).all() and np.isfinite(t).all()
    assert np.all(x//16 == np.arange(16)) and ((0 <= t) & (t <= 1)).all()
    gate_seconds = perf_counter() - start
    now = perf_counter()
    full = old.forecast(x, t)
    np.testing.assert_array_equal(full, t[x[:, :8, None] % 16, x[:, None, 8:] % 16, 0].reshape(len(x), 64))
    full_seconds = perf_counter() - now
    costs = {name: np.zeros((len(x), 16, 16), dtype=np.float32) for name in LOSSES}
    scoring = verification = 0.
    comparisons = ties = action_ties = 0
    max_drift = 0.
    coords = np.arange(16)
    for j in range(1, 16):
        for i in range(j):
            now = perf_counter()
            q = old.forecast(x[:, [i, j]], t)
            values = old.losses(q, y, full)
            for name in costs:
                costs[name][:, i, j] = values[name]
            scoring += perf_counter() - now
            now = perf_counter()
            idx = np.where((coords == i) | (coords == j), x % 16, 16)
            expected = t[idx[:, :8, None], idx[:, None, 8:], 0].reshape(len(x), 64)
            np.testing.assert_array_equal(q, expected)
            highest = expected == expected.max(1, keepdims=True)
            actions = np.where(highest, np.arange(64), 64).min(1)
            action_ties += int((highest.sum(1) > 1).sum())
            np.testing.assert_array_equal(values['action'], actions)
            won = y[np.arange(len(y)), actions]
            np.testing.assert_array_equal(values['regret'], y.max(1)-won)
            for name, target in (('mse', y), ('imitation', full)):
                err = expected - target
                np.testing.assert_allclose(values[name], np.einsum('ij,ij->i', err, err)/64,
                                           rtol=1.e-12, atol=1.e-15)
            ranks, tie, count = brute_rank(q, y)
            np.testing.assert_allclose(values['rank'], ranks, atol=1.e-15, rtol=0.)
            max_drift = max(max_drift, float(np.max(np.abs(values['rank'] - ranks))))
            comparisons += count
            ties += tie
            verification += perf_counter() - now
    distributions = {name: summary(cost) for name, cost in costs.items()}
    payload = dict(x=x, c=c, t=t, **costs)
    ARCHIVE.parent.mkdir(exist_ok=True, parents=True)
    RECEIPT.parent.mkdir(exist_ok=True, parents=True)
    with ARCHIVE.open('xb') as dst:
        np.savez(dst, **payload)
    with np.load(ARCHIVE, allow_pickle=False) as saved:
        assert set(saved.files) == set(payload)
        for name, value in payload.items():
            assert saved[name].dtype == value.dtype
            np.testing.assert_array_equal(saved[name], value)
    record = dict(task='pickup', near_mm=280, far_mm=170, input_sha=SOURCE_SHA,
                  cost_sha=old.sha(ARCHIVE), archive=str(ARCHIVE.relative_to(ROOT)),
                  code=old.sha(Path(__file__)), cost_functions=old.sha(Path(old.__file__)),
                  threshold_audit=old.sha(Path(threshold.__file__)), gate=gate,
                  source_arrays=['xt', 'yt', 'c', 't'], rows=len(x), fixtures=48,
                  permutations_per_fixture=48, pairs_per_row=120, forecasts=len(x)*120,
                  imitation_full=len(x), actions_per_forecast=64, archive_bytes=ARCHIVE.stat().st_size,
                  strict_upper_triangle=True, distributions=distributions,
                  verified=dict(all_pairs=True, unequal_outcome_comparisons=comparisons,
                                tied_forecasts_among_unequal_outcomes=ties,
                                action_max_tied=action_ties, ranking_max_abs_error=max_drift,
                                no_unequal_outcomes=int(np.count_nonzero(np.ptp(y, axis=1) == 0)),
                                tie_loss=.5, no_unequal_pairs_loss=0., saved_roundtrip=True),
                  platform=platform.platform(), numpy=np.__version__, gate_and_input_seconds=gate_seconds,
                  scoring_seconds=scoring, imitation_full_seconds=full_seconds,
                  verification_seconds=verification, wall_seconds=perf_counter()-start,
                  cpu_seconds=process_time()-cpu)
    with RECEIPT.open('x') as dst:
        json.dump(record, dst, indent=2, allow_nan=False)
    print('Saved', ARCHIVE, record['cost_sha'], gate['closest_competitor'], gate['weakest_lead'])
    print(record['verified'], record['wall_seconds'])


if __name__ == '__main__':
    run()
