"""Check recorded actions and values by explicitly enumerating depleted inventories."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results import fetch_pairing_two_orders as pilot


def enumerate_orders(q, y):
    first, second = np.indices((16, 16))
    keep = (first//4 != second//4) & (first%4 != second%4)
    choices = second[keep].reshape(16, 9)
    opt = np.empty((len(q), 16, 2), int)
    value = 2*q[..., 0].copy()
    rows = np.arange(len(q))
    for g in [0, 1]:
        future = q[:, choices, g]
        k = future.argmax(-1)
        opt[..., g] = choices[np.arange(16), k]
        value += q[rows[:, None], opt[..., g], g]
    a = value.argmax(1)
    b = opt[rows, a]
    assert (a[:, None] % 4 != b % 4).all() and (a[:, None]//4 != b//4).all()
    hit = 2*y[rows, a, 0] + y[rows, b[:, 0], 0] + y[rows, b[:, 1], 1]
    return value[rows, a]/4, hit/4


def main():
    record = json.loads((pilot.OUT / 'results.json').read_text())
    for key, file in [('code', Path(pilot.__file__)), ('protocol', pilot.OUT/'protocol.md'),
                      ('utilities', Path(pilot.base.__file__)), ('shared_evaluator', Path(pilot.late.__file__)),
                      ('bank', pilot.base.WORK/'manufacture.npz')]:
        assert pilot.base.sha(file) == record[key]
    x, y, table, p, _, _, _ = pilot.catalog()
    np.testing.assert_allclose(table, record['outcome_table'], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(p, record['role_marginal'])
    terminal = pilot.final_values(table)
    state, hit = enumerate_orders(y, y)
    np.testing.assert_array_equal(state, hit)
    np.testing.assert_array_equal(pilot.group(state), record['fixture_means']['state'])
    for k, hops in [('causal', None), ('myopic', 0), ('one_event', 1), ('two_event', 2)]:
        seq = pilot.late.plan(terminal, p, 4, hops)
        mem = pilot.late.choose(x, seq)
        q = pilot.late.predict(mem, table, 4)
        _, hit = enumerate_orders(q, y)
        np.testing.assert_array_equal(pilot.group(hit), record['fixture_means'][k])
    best = np.zeros(len(x))
    for pair in combinations(range(8), 2):
        mem = x[:, pair]
        q = pilot.late.predict(mem, table, 4)
        val, hit = enumerate_orders(q, y)
        codes = (mem % 16 + (mem // 128) * 16).T
        np.testing.assert_allclose(val, terminal[codes[0], codes[1]], atol=1e-12, rtol=0.)
        best = np.maximum(best, hit)
    np.testing.assert_array_equal(pilot.group(best), record['fixture_means']['clairvoyant_pair'])
    print('Verified all 16 first choices and nine legal second choices on', len(x), 'inventories,',
          'four retention rules and the 28-pair outcome bound.')


if __name__ == '__main__':
    main()
