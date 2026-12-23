"""Development screen for delayed two-puck orders on the existing FetchSlide bank."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results.fetch_pairing import WORK, OUT, allpairs, decisions, obs, paired, read, sha

DEST = OUT.parent / 'fetch_pairing_late_20261219'
ORDERS = ('pickup', 'offset')
N_FIX, REPS = 64, 128


def archived():
    banks = {}
    checksums = {}
    for order in ORDERS:
        file = WORK / 'rack' / f'{order}.npz'
        checksums[order] = sha(file)
        with np.load(file, allow_pickle=False) as f:
            a = {k: f[k] for k in ('x', 'index', 't', 'p', 'c', 'y', 'tokens_ref')}
        panel = json.loads((OUT / f'{order}_panel.json').read_text())
        for k, name in (('t', 'model'), ('p', 'probabilities'), ('c', 'center')):
            np.testing.assert_array_equal(a[k], panel[name])
        for seed in (17, 29, 43):
            record = json.loads((OUT / f'{order}_gru{seed}.json').read_text())
            assert record['input_sha'] == checksums[order]
        banks[order] = a
    left, right = banks.values()
    for k in ('index', 'x', 'p', 'c'):
        np.testing.assert_array_equal(left[k], right[k])
    index = left['index']
    expected = np.random.default_rng(89571).random((N_FIX, REPS, 2, 16)).argsort(-1)[..., :8]
    np.testing.assert_array_equal(index, expected)
    dev = read('recheck')
    checksums['recheck'] = sha(WORK / 'recheck.npz')
    np.testing.assert_array_equal(dev['seed'], np.arange(73100, 73164))
    assert dev['contact'][..., 0].all() and not dev['violation'].any() and not dev['probe_exit'].any()
    assert dev['history'].shape == (N_FIX, 4, 9) and np.isfinite(dev['history']).all()
    with np.load(WORK / 'recheck.npz') as f:
        assert f['state'].shape[0] == N_FIX
        final = f['trace'][..., -1, 3:9]
    displacement = final - dev['history'][:, None, None, -1, 3:9]
    np.testing.assert_array_equal(displacement[..., 3:], dev['delta'])
    z = (obs(dev) - panel['shift']) / panel['scale']
    codes = ((z[..., None, :] - left['c'])**2).sum(-1).argmin(-1)
    x = np.take_along_axis(codes[:, None], index, 3).reshape(-1, 16) + 16 * np.arange(16)
    np.testing.assert_array_equal(x, left['x'])
    near, far = index[:, :, 0, :, None], index[:, :, 1, None, :]
    sampled = displacement[np.arange(N_FIX)[:, None, None, None], near, far]
    for bank, request in zip(banks.values(), (.28, .32)):
        hit = (np.abs(sampled[..., 0] - request) <= .03) & (np.abs(sampled[..., 3] - .17) <= .03)
        np.testing.assert_array_equal(hit.reshape(-1, 64, 1), bank['y'])
    t = np.concatenate([v['t'] for v in banks.values()], axis=-1)
    y = np.concatenate([v['y'] for v in banks.values()], axis=-1)
    p = left['p'].reshape(2, 16) * 2
    np.testing.assert_allclose(p.sum(1), 1.)
    return left['x'], t, y, p, left['c'], banks, checksums


def predict(tokens, table, n):
    idx = np.full((len(tokens), 16), 16, int)
    idx[np.arange(len(tokens))[:, None], tokens // 16] = tokens % 16
    return table[idx[:, :n, None], idx[:, None, 8:8+n]].reshape(len(idx), n*n, -1)


def terminal(table):
    margin = np.concatenate([table[:16, 16], table[16, :16]])
    v = np.maximum(np.maximum(margin[:, None], margin[None, :]), table[16, 16])
    v[:16, 16:] = np.maximum(v[:16, 16:], table[:16, :16])
    v[16:, :16] = v[:16, 16:].transpose(1, 0, 2)
    return v


def step(value, role, p):
    u = value[:, role*16:role*16+16]
    return np.maximum(value[:, :, None], np.maximum(u[:, None], u[None, :])) @ p[role]


def plan(v, p, n, horizon=None):
    seq = []
    for j in range(2, 2*n):
        val = v
        last = 2*n if horizon is None else min(2*n, j+1+horizon)
        for k in reversed(range(j+1, last)):
            val = step(val, int(k >= n), p)
        seq.append(val)
    return seq


def choose(x, seq):
    mem = x[:, :2].copy()
    assert len(seq) == x.shape[1] - 2
    for j, value in enumerate(seq, 2):
        options = allpairs(np.column_stack((mem, x[:, j])))
        ids = options % 16 + (options // 128) * 16
        q = value[ids[:, :, 0], ids[:, :, 1]]
        mem = options[np.arange(len(x)), q.argmax(1)]
        assert mem.dtype == np.uint8 and mem.nbytes == 2 * len(x)
    assert (mem[:, 0] < mem[:, 1]).all()
    return mem


def threshold_sequences(table, p, n, final):
    h = table[:16, :16]
    peak = h.max(1).mean(-1)
    utility = h.mean(-1) @ p[1]
    ranks = dict(peak=peak[:, None] + peak[None, :],
                 utility=utility[:, None] + utility[None, :],
                 coverage=np.maximum(h[:, None], h[None, :]).mean(-1) @ p[1])
    for name, rank in ranks.items():
        before = np.zeros((32, 32))
        before[:16, :16] = rank
        start = [before] * (n-2)
        yield name + '_immediate', start + [final] * n
        commit = np.full((32, 32), -1.)
        commit[:16, :16] = .5
        commit[:16, 16:] = h.mean(-1)
        yield name + '_half', start + [commit] * (n-1) + [final]


def compact(x, table, p, centers, n):
    bits = 8 // n
    bins = 2**bits
    h = table[:16, :16]
    values = dict(travel=np.tile(centers[:, 0], (2, 1)), impulse=np.tile(centers[:, 1], (2, 1)),
                  utility=np.stack([h.mean(-1) @ p[1], h.mean(-1).T @ p[0]]),
                  potential=np.stack([h.max(1).mean(-1), h.max(0).mean(-1)]))
    for name, v in values.items():
        code = v.argsort(1, kind='stable').argsort(1) * bins // 16
        word = np.zeros(len(x), np.uint16)
        for i in range(2*n):
            word |= code[int(i >= n), x[:, i] % 16].astype(np.uint16) << (bits*i)
        assert word.nbytes == 2 * len(x)
        weights = np.eye(bins)[code].transpose(0, 2, 1) * p[:, None]
        weights /= weights.sum(-1, keepdims=True)
        coarse = np.einsum('ai,bj,ijg->abg', weights[0], weights[1], h)
        idx = (word[:, None] >> (np.arange(2*n)*bits)) & (bins - 1)
        pred = coarse[idx[:, :n, None], idx[:, None, n:]].reshape(len(x), n*n, 2)
        yield 'packed_' + name, pred


def screen(data, n):
    tokens, table, all_y, p, centers, banks, _ = data
    x = tokens[:, np.r_[:n, 8:8+n]]
    y = all_y.reshape(len(x), 8, 8, 2)[:, :n, :n].reshape(len(x), n*n, 2)
    outcomes, timing, controls = {}, {}, []
    def add(label, hits, control=False):
        assert hits.shape == (len(x), 2)
        outcomes[label] = hits.reshape(N_FIX, REPS, 2).mean(1)
        if control:
            controls.append(label)

    def test(label, policy, control=True):
        before = perf_counter()
        z = policy()
        if control or label == 'causal':
            assert z.shape == (len(x), 2) and z.dtype == np.uint8
            assert np.all((z[:, :, None] == x[:, None]).any(-1))
            assert np.all(z[:, 0] != z[:, 1])
        add(label, decisions(predict(z, table, n), y), control)
        timing[label] = perf_counter() - before
        return z

    add('recent_reactive', y.mean(1))
    add('state', y.max(1))
    add('no_common_optimal_action', y.max(1) != y.min(1))
    test('full', lambda: x, False)
    test('empty', lambda: x[:, :0], False)
    means = lambda k: outcomes[k].mean(1)
    history = means('full') - means('recent_reactive')
    state = means('state') - means('recent_reactive')
    print(n, 'F1 history, state gains', paired(history), paired(state), flush=True)
    assert history.mean() >= .15 and state.mean() >= .15
    per_order = terminal(table)
    v = per_order.mean(-1)
    both = plan(v, p, n)
    mem = test('causal', lambda: choose(x, both), False)
    np.testing.assert_allclose(predict(mem, table, n).max(1), per_order[
        mem[:, 0] % 16 + 16*(mem[:, 0]//128), mem[:, 1] % 16 + 16*(mem[:, 1]//128)])
    informed = []
    for i, bank in enumerate(banks.values()):
        specific = choose(x, plan(per_order[..., i], p, n))
        if n == 8:
            np.testing.assert_array_equal(specific, bank['tokens_ref'])
        informed.append(decisions(predict(specific, table, n), y)[:, i])
    add('order_known', np.column_stack(informed))
    test('first_contact', lambda: x[:, :2])
    test('fifo', lambda: x[:, -2:])
    test('first_last', lambda: x[:, [0, -1]])
    test('first_each', lambda: x[:, [0, n]])
    test('last_each', lambda: x[:, [n-1, -1]])

    def reservoir():
        z = x[:, :2].copy()
        rng = np.random.default_rng(77114)
        for j in range(2, 2*n):
            slot = rng.integers(j+1, size=len(x))
            update = slot < 2
            z[update, slot[update]] = x[update, j]
        return z
    test('reservoir', reservoir)
    for i, name in enumerate(('travel', 'impulse')):
        for sign, side in ((-1, 'low'), (1, 'high')):
            utility = np.tile(sign * centers[:, i], 2)
            rule = utility[:, None] + utility[None]
            test(name + '_' + side, lambda: choose(x, [rule] * (2*n-2)))
    for k, steps in (('immediate', 0), ('one_event', 1)):
        seq = plan(v, p, n, steps)
        test(k, lambda: choose(x, seq))
    for label, seq in threshold_sequences(table, p, n, v):
        test(label, lambda: choose(x, seq))
    for label, pred in compact(x, table, p, centers, n):
        add(label, decisions(pred, y), True)
    if n == 8:
        for i, order in enumerate(ORDERS):
            scores = []
            for seed in (17, 29, 43):
                tag = f'{order}_gru{seed}'
                receipt = json.loads((OUT / f'{tag}.json').read_text())
                with np.load(WORK / 'rack' / f'{tag}.npz') as f:
                    assert f['word'].shape == (len(x), 2) and f['word'].dtype == np.uint8
                    hit = y[np.arange(len(x)), f['pick'][:, 0]]
                np.testing.assert_array_equal(hit[:, i].reshape(N_FIX, REPS).mean(1),
                                              receipt['fixture_means'])
                scores.append(hit)
            add(order + '_gru_transfer', np.mean(scores, 0), True)
    best = max(controls, key=lambda k: means(k).mean())
    lead = means('causal') - means(best)
    retention = (means('causal') - means('recent_reactive')).mean() / history.mean()
    passed = history.mean() >= .15 and retention >= .7 and lead.mean() >= .10
    print(n, 'E3', best, 'recovery', retention, 'lead', paired(lead), 'passes first checks', passed)
    return dict(actions=n*n, reported_units='fraction', best=best, controls=controls,
                gains=dict(history=paired(history), state=paired(state), lead=paired(lead),
                           early_disclosure=paired(means('order_known') - means('causal'))),
                recovery=retention, decision='needs further qualification' if passed else 'reject',
                scores={k: paired(means(k)) for k in outcomes},
                paired_lead={k: paired(means('causal') - means(k)) for k in controls},
                by_order={k: v.mean(0).tolist() for k, v in outcomes.items()},
                fixtures={k: v.tolist() for k, v in outcomes.items()}, batch_seconds=timing)


if __name__ == '__main__':
    raw = archived()
    result = dict(protocol=sha(DEST / 'protocol.md'), code=sha(Path(__file__)),
                  inputs=raw[-1], primary=screen(raw, 4), sensitivity=screen(raw, 8))
    with (DEST / 'results.json').open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
