"""Read-only replay of sparse PushT development forecasts from complete fit receipts."""
import argparse
import json
from pathlib import Path

import torch

from scripts.aggregate_results import acquisition_sparse as G
from scripts.train_scorer import acquisition_pusht as A

WORK = G.ROOT/'build/acquisition_crossover_local_20261212'
CACHE = G.ROOT/'build/acquisition_sparse_20261214'
PACK = 'acquisition_pusht_20261212'
CLOCKS = 'acquisition_crossover_20261212'
TOL = 5e-5
FIRST = 6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, digest):
    require(G.sha(path) == digest, f'Changed replay input {path}')
    return torch.load(path, map_location='cpu', weights_only=True)


def complete(arms):
    require(arms and set(arms) <= set(G.ARMS) and len(arms) == len(set(arms)), 'Unknown or repeated arm')
    cells = {(v, a, s):G.OUT/v/f'{a}_{s}.json' for a in G.ARMS if a in arms
             for v in G.NAMES for s in G.SEEDS}
    missing = [str(p.relative_to(G.OUT)) for p in cells.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Incomplete post-fit grid. Missing '+', '.join(missing))
    return {cell:receipt(*cell) for cell in cells}


def receipt(version, arm, seed):
    if not __debug__:
        raise RuntimeError('The existing aggregation checks require enabled assertions')
    compare, record = G.check(version, seed, arm)
    path = G.OUT/version/f'{arm}_{seed}.json'
    packet = G.read(path)
    require(packet['scores'] == compare['sparse'] and G.sha(path) == record['hashes'][str(path.relative_to(G.ROOT))],
            'Receipt changed during verification')
    dev = packet['development']
    require(dev == G.read(G.RUNS/CLOCKS/version/'validation_clocks.json')
            and (dev['version'], dev['split'], dev['count'], dev['first']) == (version, 'validation', 96, FIRST)
            and dev['source_sha256'] == G.sha(G.ROOT/'scripts/prepare_data/acquisition_pusht_crossover.py'),
            'Development clock package mismatch')
    counts = packet['scores']['counts']
    require(counts['updates'] == 0 and counts['paths'] == 96 and counts['selector_batches'] == dev['last']-5
            and all(counts[k] == dev['queries'] for k in
                    ('sampled_queries', 'active_decisions', 'reader_calls', 'selector_calls', 'base_calls')),
            'Incomplete development counts')
    require(len(bytes.fromhex(record['checkpoint'])) == 32, 'Invalid selector digest')
    return packet, record['hashes']


def inputs(version, packet):
    dev = packet['development']
    root = WORK/PACK/version
    require(G.read(root/'groups.json') == packet['families'], 'Family order mismatch')
    val = verified(root/'validation.pt', dev['input_sha256'])
    y = verified(WORK/CLOCKS/version/'validation_clocks.pt', dev['sha256'])
    basis = verified(root/'bases.pt', dev['basis_sha256'])
    q = val['q']
    require(q.shape == (96,) and int(q.max()) == dev['last'] and int(q.min()) > FIRST+20
            and int((q-FIRST+1).sum()) == dev['queries'], 'Incorrect active clock grid')
    require(set(y) == {'y', 'squared'} and basis['basis'].shape == (5120, 128)
            and basis['offset'].shape == (2, 5120), 'Unexpected target representation')
    for gap, suffix in ((0, ''), (20, '_control')):
        at = (torch.arange(len(q)), q-gap)
        torch.testing.assert_close(y['y'][at], val['y'+suffix], atol=2e-4, rtol=1e-5)
        torch.testing.assert_close(y['squared'][at], val['squared'+suffix])
    return val, y, basis


def world(version, seed, packet):
    path = WORK/PACK/version/f'reader_{seed}'/'reader.pt'
    state = verified(path, packet['fit']['signature']['world'])
    base, adapter = A.Reader(), A.Reader(True)
    base.load_state_dict(state['recent'])
    adapter.load_state_dict(state['full'])
    return base.eval().requires_grad_(False), adapter.eval().requires_grad_(False)


def close(x, y, label):
    require(x.shape == y.shape, f'Shape mismatch in {label}')
    error = float((x.double()-y.double()).abs().max())
    require(error <= TOL, f'{label} maximum absolute discrepancy {error} exceeds {TOL}')
    return error


@torch.no_grad()
def verify_selector(val, trace, params):
    """Local CPU checkpoints permit a separate replay of every greedy deletion."""
    net = A.F.R.Scorer()
    net.load_state_dict(params)
    net.eval()
    q = val['q']
    order = q.argsort(descending=True, stable=True)
    kept = torch.arange(2).expand(len(q), -1)
    for t in range(FIRST, int(q.max())+1):
        ids = order[q[order] >= t]
        clock = torch.full_like(ids, t)
        pool = torch.cat((kept[:len(ids)], (clock-4)[:, None]), dim=1)
        drop = net(A.features(val, ids, clock, pool)).argmax(1)
        keep = torch.arange(3)[None, :] != drop[:, None]
        kept = pool[keep].reshape(-1, 2)
        require(torch.equal(kept, trace[ids, t-FIRST]), f'Greedy trace mismatch at clock {t}')


@torch.no_grad()
def replay(data, models, scores, selector=None):
    val, targets, b = data
    base, adapter = models
    q, p, action = (val[k] for k in ('q', 'p', 'actions'))
    require(q.tolist() == scores['q'], 'Stop clocks differ from the local data')
    trace = torch.tensor(scores['retained'])
    require(trace.dtype == torch.int64, 'Frame indices must be integers')
    if selector is not None:
        verify_selector(val, trace, selector)
    saved = torch.tensor(scores['mse'], dtype=torch.float64)
    values = torch.zeros_like(saved)
    prev = torch.cat((torch.zeros_like(action[:, :1]), action), dim=1)
    frame = torch.cat((p, prev[:, :p.shape[1]]), dim=2)
    basis, offset = b['basis'].double(), b['offset'].double()
    errors = dict(final_full=0., earlier_full=0.)
    queries, snapshots = 0, 0
    for t in range(FIRST, int(q.max())+1):
        rows = torch.where(q >= t)[0]
        pair = trace[rows, t-FIRST]
        recent = frame[rows, t-3:t+1].flatten(1)
        plan = action[rows, t:t+12].flatten(1)
        context = torch.cat((recent, plan), dim=1)
        slots = torch.cat((frame[rows[:, None], pair], ((t-pair)/64.)[..., None]), dim=2)
        coeff = base(context)+adapter(context, slots, torch.ones_like(pair, dtype=torch.bool))
        decoded = coeff.double() @ basis.T
        observed_dot = (coeff.double()*targets['y'][rows, t].double()).sum(-1)
        mse = (decoded.square().sum(-1) + targets['squared'][rows, t].double()-2*observed_dot)/len(basis)
        require(torch.isfinite(mse).all() and (mse >= 0).all(), 'Invalid forecast error')
        values[rows, t-FIRST] = mse
        queries += len(rows)
        for gap, field, name in ((0, 'target', 'final_full'), (20, 'target_control', 'earlier_full')):
            match = q[rows] == t+gap
            if match.any():
                truth = val[field][rows[match]].double()
                direct = (decoded[match]+offset-truth).square().mean(-1)
                errors[name] = max(errors[name], close(direct, mse[match], name),
                                   close(direct, saved[rows[match], t-FIRST], name))
                snapshots += len(direct)
    require(queries == int((q-FIRST+1).sum()) and snapshots == 2*len(q), 'Missing clock or full target')
    for i, h in enumerate((6, 12)):
        errors[f'h{h}'] = close(values[..., i], saved[..., i], f'horizon +{h}')
    earlier = torch.stack([x[:t-FIRST].mean() for x, t in zip(values, q.tolist())])
    end = values[torch.arange(len(q)), q-FIRST].mean(1)
    for name, computed in [('early', earlier), ('terminal', end), ('mixed', (earlier+end)/2)]:
        errors[name] = close(computed, torch.tensor(scores[name], dtype=torch.float64), name)
    return dict(queries=queries, full_target_clocks=snapshots, max_abs_error=errors,
                selector_replayed=selector is not None)


def check(arms):
    cells = complete(arms)
    results = []
    for v in G.NAMES:
        group = [(a, s, packet, hashes) for (version, a, s), (packet, hashes) in cells.items() if version == v]
        data = inputs(v, group[0][2])
        for arm, seed, packet, hashes in group:
            sig = packet['fit']['signature']
            selector = None
            if arm == 'cold4':
                selector = verified(CACHE/f'cold4_{v}_{seed}.pt', packet['fit']['checkpoint'])
            audit = replay(data, world(v, seed, packet), packet['scores'], selector)
            results.append(dict(version=v, arm=arm, seed=seed, selector=packet['fit']['checkpoint'],
                                world=sig['world'], source=hashes, **audit))
    return dict(torch=str(torch.__version__), tolerance=TOL, replay_script=G.sha(Path(__file__)),
                aggregate_script=G.sha(Path(G.__file__)), cells=results,
                targets={v:G.read(G.RUNS/CLOCKS/v/'validation_clocks.json') for v in G.NAMES})


def render(data, stem):
    group = data['cells']
    n = sum(r['queries'] for r in group)
    k = sum(r['full_target_clocks'] for r in group)
    selectors = sum(r['selector_replayed'] for r in group)
    lines = ['# Independent PushT forecast replay', '',
             f'[Protocol](protocol.md) · [Checks and input hashes]({stem}.json)', '',
             f'All {len(group)} fits passed. Each uses the 96 development histories. Across fits the '
             f'replay checked {n:,} query clocks and {2*n:,} horizon losses. Each entry is the '
             'largest absolute discrepancy across a fit. The tolerance is 0.00005.', '',
             '| Arm | Rendering | Seed | +6 | +12 | Full targets | Episode summaries |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in group:
        e = row['max_abs_error']
        errors = [e['h6'], e['h12'], max(e['earlier_full'], e['final_full']),
                  max(e['early'], e['terminal'], e['mixed'])]
        lines.append(f"| {row['arm']} | {row['version']} | {row['seed']} | "
                     + ' | '.join(f'{x:.3g}' for x in errors)+' |')
    lines += ['', 'The replay checks family order, causal frame retention, checkpoint references and '
              'source hashes before scoring. It reconstructs four recent frames, two stored frames, '
              'their incoming actions and ages, and the recorded action plan from the validation inputs. '
              'It runs the frozen world model on CPU without candidate tables or sparse scoring code.', '',
              'At every active clock, the decoded forecast norm, observed target norm and target '
              'projection into the forecast basis give the full squared error. The archive also '
              f'contains full 5,120-dimensional observed targets at {k:,} clocks across fits, the '
              'final clock and 20 decisions earlier. Those direct errors were checked against both '
              'the projected calculation and the receipt.', '',
              f'The replay independently reproduced every greedy write for {selectors} local CPU fits. '
              'For H200 fits it checks the saved greedy path and its forecast errors. The H200 selector '
              'weights are referenced by digest and are not loaded locally. No training, new performance '
              'comparison or confirmation evaluation is included.', '']
    return '\n'.join(lines)


def main(arms):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = check(arms)
    chosen = [a for a in G.ARMS if a in arms]
    stem = 'replay' if tuple(chosen) == G.ARMS else 'replay_'+'_'.join(chosen)
    report = render(result, stem)
    G.save(G.OUT/(stem+'.json'), json.dumps(result, indent=2, allow_nan=False)+'\n')
    G.save(G.OUT/(stem+'.md'), report)
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arms', nargs='+', choices=G.ARMS, default=G.ARMS)
    main(parser.parse_args().arms)
