"""Two successive timed handoffs on previously simulated FetchSlide training fixtures."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results import fetch_pairing as base
from scripts.aggregate_results import fetch_pairing_late as late

OUT = base.OUT.parent / 'fetch_pairing_two_orders_20261219'
N, REP = 16, 128
ACTIONS = np.arange(16)
LEGAL = ((ACTIONS[:, None] // 4 != ACTIONS[None] // 4) &
         (ACTIONS[:, None] % 4 != ACTIONS[None] % 4))
assert (LEGAL.sum(1) == 9).all()


def catalog():
    raw = base.read('manufacture')
    np.testing.assert_array_equal(raw['seed'], np.arange(72500, 72548))
    with np.load(base.WORK / 'manufacture.npz') as bank:
        last = bank['trace'][..., -1, 3:9]
        assert bank['state'].shape[0] == 48
    delta = last - raw['history'][:, None, None, -1, 3:9]
    np.testing.assert_array_equal(delta[..., 3:], raw['delta'])
    assert not raw['probe_exit'].any()
    ok = raw['contact'][..., 0] & ~raw['violation'] & (np.abs(delta[..., 3]-.17) <= .03)
    goals = (ok[..., None] & (np.abs(delta[..., 0, None] - [.28, .32]) <= .03)).astype(float)
    fit = {k: v[:32] for k, v in raw.items()}
    test = {k: v[32:] for k, v in raw.items()}
    train, pilot, centers, shift, scale = base.encode(fit, test, bits=4)
    table = base.fitmap(train, goals[:32], centers * 2.)
    mass = np.stack([np.bincount(train[:, i].ravel(), minlength=16) for i in range(2)])
    p = mass / mass.sum(1, keepdims=True)
    idx = np.random.default_rng(191219).random((N, REP, 2, 16)).argsort(-1)[..., :4]
    sx = np.take_along_axis(pilot[:, None], idx, 3).reshape(-1, 8)
    x = (sx + np.r_[:4, 8:12]*16).astype(np.uint8)
    ii, jj = idx[:, :, 0, :, None], idx[:, :, 1, None, :]
    y = goals[32:][np.arange(N)[:, None, None, None], ii, jj].reshape(-1, 16, 2)
    return x, y, table, p, centers, shift, scale


def solve(q, weights=(.5, .5), greedy=False):
    """One first action for all still possible second orders."""
    assert q.ndim == 3 and q.shape[1:] == (16, 2)
    future = np.where(LEGAL[None, :, :, None], q[:, None], -np.inf)
    best = future.max(2)
    value = .5 * (q[..., 0] + (best * weights).sum(-1))
    first = (q[..., 0] if greedy else value).argmax(1)
    row = np.arange(len(q))
    second = future[row, first].argmax(1)
    assert LEGAL[first[:, None], second].all()
    return value[row, first], first, second


def evaluate(q, y, greedy=False):
    _, first, second = solve(q, greedy=greedy)
    row = np.arange(len(q))
    a = y[row, first, 0]
    b = y[row[:, None], second, np.arange(2)]
    return np.stack([a, b[:, 0], b[:, 1]], axis=1)


def utility(hits):
    return .5 * hits[:, 0] + .25 * (hits[:, 1] + hits[:, 2])


def final_values(table, weights=(.5, .5)):
    i, j = np.indices((32, 32))
    first = (i//16)*128 + i % 16
    second = (j//16)*128 + j % 16 + (i//16 == j//16)*16
    tokens = np.stack([first, second], -1).reshape(-1, 2)
    values = solve(late.predict(tokens, table, 4), weights)[0].reshape(32, 32)
    np.testing.assert_allclose(values, values.T, atol=1.e-12, rtol=0.)
    return values


def half_rules(t, p, terminal):
    for key, score in [('average', .75*t[:, :, 0]+.25*t[:, :, 1]), ('first', t[:, :, 0])]:
        h = score[:16, :16]
        peak = h.max(1)
        ranks = dict(peak=peak[:, None]+peak[None, :],
                     coverage=np.maximum(h[:, None], h[None, :]) @ p[1])
        for name, rank in ranks.items():
            before = np.zeros((32, 32))
            before[:16, :16] = rank
            commit = np.full((32, 32), -1.)
            commit[:16, :16] = .5
            commit[:16, 16:] = h
            yield key + '_' + name + '_half', [before]*2 + [commit]*3 + [terminal]


def bounds(x, y, table, terminal):
    best = np.zeros(len(x))
    best_evidence = np.zeros(len(x))
    best_pred = np.full(len(x), -np.inf)
    for i, j in combinations(range(8), 2):
        mem = x[:, [i, j]]
        q = late.predict(mem, table, 4)
        val = solve(q)[0]
        ids = mem % 16 + (mem // 128)*16
        np.testing.assert_allclose(terminal[ids[:, 0], ids[:, 1]], val, rtol=0., atol=1.e-12)
        observed = utility(evaluate(q, y))
        best = np.maximum(best, observed)
        best_evidence = np.where(val > best_pred, observed, best_evidence)
        best_pred = np.maximum(best_pred, val)
    return best, best_evidence


def group(v):
    return np.asarray(v).reshape(N, REP).mean(1)


def run():
    x, y, table, p, centers, shift, scale = catalog()
    state, _, _ = solve(y)
    recent = y.mean(1) @ np.array([.75, .25])
    full = late.predict(x, table, 4)
    outcomes, controls, parts = {}, [], {}

    def add(label, pred, control=True, greedy=False):
        hits = evaluate(pred, y, greedy)
        value = utility(hits)
        assert (value <= state).all()
        outcomes[label] = group(value)
        if control:
            controls.append(label)
        a, b = hits[:, 0], hits[:, 1:].mean(1)
        parts[label] = dict(first=a.mean(), second=b.mean(), both=(a*b).mean(),
                            second_pickup=hits[:, 1].mean(), second_offset=hits[:, 2].mean())
        return value

    def test(label, mem, control=True):
        assert mem.dtype == np.uint8 and mem.nbytes == 2*len(x)
        assert (mem[:, 0] != mem[:, 1]).all()
        assert np.all((mem[:, :, None] == x[:, None]).any(-1))
        return add(label, late.predict(mem, table, 4), control)

    add('empty', late.predict(x[:, :0], table, 4), False)
    outcomes['state'] = group(state)
    outcomes['recent_reactive'] = group(recent)
    outcomes['no_common_optimum'] = group(state > recent)
    outcomes['state_greedy'] = group(utility(evaluate(y, y, greedy=True)))
    add('state_optimized', y, False)
    np.testing.assert_array_equal(outcomes['state_optimized'], outcomes['state'])
    add('full', full, False)
    add('full_greedy', full, False, greedy=True)
    hist = outcomes['full'] - group(recent)
    state_gap = group(state-recent)
    print('F1', base.paired(hist), base.paired(state_gap), flush=True)
    prior = solve(full, greedy=True)[1]
    planned = solve(full)[1]
    changes = group(prior != planned)
    terminal = final_values(table)
    pair = late.choose(x, late.plan(terminal, p, 4))
    actual = test('causal', pair, False)
    add('causal_greedy', late.predict(pair, table, 4), False, greedy=True)
    revealed = []
    for g in range(2):
        prob = np.eye(2)[g]
        chosen = late.choose(x, late.plan(final_values(table, prob), p, 4))
        _, a, b = solve(late.predict(chosen, table, 4), prob)
        row = np.arange(len(x))
        revealed.append(.5*(y[row, a, 0] + y[row, b[:, g], g]))
    outcomes['early_disclosure'] = group(np.mean(revealed, axis=0))
    test('first_contact', x[:, :2])
    test('fifo', x[:, -2:])
    test('first_last', x[:, [0, -1]])
    test('first_each', x[:, [0, 4]])
    test('last_each', x[:, [3, 7]])
    reservoir = x[:, :2].copy()
    rng = np.random.default_rng(77114)
    for j in range(2, 8):
        dest = rng.integers(j+1, size=len(x))
        ok = dest < 2
        reservoir[ok, dest[ok]] = x[ok, j]
    test('reservoir', reservoir)
    for i, sensor in enumerate(('travel', 'impulse')):
        for sign, direction in ((-1, 'low'), (1, 'high')):
            val = np.tile(sign*centers[:, i], 2)
            test(sensor+'_'+direction, late.choose(x, [val[:, None]+val[None, :]]*6))
    for key, hops in (('myopic', 0), ('one_event', 1), ('two_event', 2)):
        test(key, late.choose(x, late.plan(terminal, p, 4, hops)))
    for key, seq in half_rules(table, p, terminal):
        test(key, late.choose(x, seq))
    for key, pred in late.compact(x, table, p, centers, 4):
        add(key, pred)
    ceiling, supported = bounds(x, y, table, terminal)
    assert (ceiling >= actual).all() and (ceiling <= state).all()
    outcomes['clairvoyant_pair'] = group(ceiling)
    outcomes['best_forecast_pair'] = group(supported)
    strongest = max(controls, key=lambda k: outcomes[k].mean())
    lead = group(actual) - outcomes[strongest]
    recovery = (actual-recent).mean()/hist.mean()
    possible = hist.mean() >= .15 and recovery >= .70 and lead.mean() >= .10
    print('E3', strongest, recovery, base.paired(lead), possible)
    diagnostic = dict(full_history_gain=hist, state_gain=state_gap,
                      state_planning_gain=group(state)-outcomes['state_greedy'],
                      full_changes_first=changes, full_planning_gain=outcomes['full']-outcomes['full_greedy'],
                      lead=lead, margin=group(actual-recent)-.7*hist,
                      privileged_room=group(ceiling)-outcomes[strongest],
                      goal_disclosure=outcomes['early_disclosure']-group(actual))
    return dict(code=base.sha(Path(__file__)), shared_evaluator=base.sha(Path(late.__file__)),
                utilities=base.sha(Path(base.__file__)), protocol=base.sha(OUT/'protocol.md'),
                bank=base.sha(base.WORK/'manufacture.npz'), train=[72500, 72531], pilot=[72532, 72547],
                replicas=REP, outcome_table=table.tolist(), role_marginal=p.tolist(),
                centers=centers.tolist(), shift=shift.tolist(), scale=scale.tolist(),
                reported_units='fraction', best=strongest, controls=controls, recovery=recovery,
                decision='requires additional qualification' if possible else 'reject',
                statistics={k: base.paired(v) for k, v in diagnostic.items()},
                scores={k: base.paired(v) for k, v in outcomes.items()}, components=parts,
                fixture_means={k: v.tolist() for k, v in outcomes.items()})


if __name__ == '__main__':
    results = run()
    with (OUT/'results.json').open('x') as f:
        json.dump(results, f, indent=2, allow_nan=False)
