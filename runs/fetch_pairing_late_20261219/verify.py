"""Post-screen trace and decision audit. This does not fit or choose a policy."""
import json
from pathlib import Path
from itertools import combinations
import numpy as np

from scripts.aggregate_results import fetch_pairing_late as run


def inspect(n, panel, data):
    x, t, y, p, _, _, _ = data
    x = x[:, np.r_[:n, 8:8+n]]
    y = y.reshape(len(x), 8, 8, 2)[:, :n, :n].reshape(len(x), n*n, 2)
    terminal = run.terminal(t).mean(2)
    plans = run.plan(terminal, p, n)
    one = run.plan(terminal, p, n, 1)
    # Enumerate the last decision of each request from a shared two-item memory.
    exact = np.zeros(len(x))
    by_order = np.zeros((len(x), 2))
    for i, j in combinations(range(2*n), 2):
        tokens = x[:, [i, j]]
        pred = run.predict(tokens, t, n)
        ids = tokens % 16 + (tokens // 128) * 16
        np.testing.assert_allclose(pred.max(1).mean(1), terminal[ids[:, 0], ids[:, 1]])
        act = pred.argmax(1)
        hits = y[np.arange(len(y))[:, None], act, np.arange(2)]
        exact = np.maximum(exact, hits.mean(1))
        by_order = np.maximum(by_order, hits)
    for name, values in [('causal', plans), ('one_event', one)]:
        # Explicitly score keeping both incumbents, replacing the first or replacing the second.
        a, b = x[:, 0], x[:, 1]
        code = lambda s: s % 16 + 16 * (s // 128)
        for j, v in enumerate(values, 2):
            c = x[:, j]
            stay = v[code(a), code(b)]
            first = v[code(b), code(c)]
            second = v[code(a), code(c)]
            u = (first >= second) & (first >= stay)
            w = (second > first) & (second >= stay)
            a, b = np.where(u, b, a), np.where(u | w, c, b)
        mem = np.stack((a, b), 1)
        np.testing.assert_array_equal(mem, run.choose(x, values))
        goal = run.predict(mem, t, n).argmax(1)
        hit = y[np.arange(len(y))[:, None], goal, np.arange(2)]
        np.testing.assert_array_equal(hit.reshape(64, 128, 2).mean(1), panel['fixtures'][name])
        assert (hit.mean(1) <= exact).all()
    oracle = exact.reshape(64, 128).mean(1)
    ref = np.mean(panel['fixtures']['causal'], 1)
    return dict(shared_record_outcome_ceiling=run.paired(oracle),
                separate_record_outcome_ceiling=run.paired(by_order.reshape(64, -1).mean(1)),
                gap_to_shared_ceiling=run.paired(oracle-ref))


if __name__ == '__main__':
    panel = json.loads((run.DEST / 'results.json').read_text())
    assert run.sha(run.DEST / 'protocol.md') == panel['protocol']
    assert run.sha(Path(run.__file__)) == panel['code']
    data = run.archived()
    assert panel['inputs'] == data[-1]
    print(json.dumps(dict(primary=inspect(4, panel['primary'], data),
                          sensitivity=inspect(8, panel['sensitivity'], data)), indent=2))
