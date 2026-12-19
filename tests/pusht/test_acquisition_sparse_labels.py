"""Compare on-demand B0 supervision against the original exhaustive construction."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.train_scorer import acquisition_sparse_labels as S
from scripts.train_scorer.acquisition_pusht_test import artificial

A, X, F = S.A, S.X, S.F


def synthetic():
    package, basis = artificial()
    d = {k:package[k] for k in A.TRAIN_KEYS}
    d['q'][0] = F.FIRST
    target = torch.randn(len(d['q']), 9, 2, basis['mean'].numel())
    y = dict(y=target @ basis['basis'], squared=target.square().sum(-1))
    for name in y:
        y[name][torch.arange(len(d['q'])), d['q']] = d[name]
    base, adapter = A.Reader(), A.Reader(True)
    torch.nn.init.normal_(adapter.head[-1].weight, std=.13)
    for m in (base, adapter):
        m.eval().requires_grad_(False)
    return d, y, basis, base, adapter


@torch.no_grad()
def exhaustive(package, states):
    """Fresh in-memory reference only. No archived costs or state files."""
    d, y, b, base, adapter = package
    terminal, last_count = A.terminal_table(d, b, base, adapter)
    costs, stats = X.tables(d, y, b, base, adapter, terminal.mean(-1))
    references = {}
    for mixed in (False, True):
        held = X.held_costs(d['q'], costs, mixed)
        probs = F.targets(held, states)
        triples = []
        for r, t, i, j, a in states.tolist():
            columns = [F.pair_id(j, a), F.pair_id(i, a), F.pair_id(i, j)]
            triples.append(held[t][r, columns])
        references[mixed] = torch.stack(triples), probs, stats['pairs'] if mixed else last_count
    return references


def requested(q, states, mixed):
    keys = []
    for r, t, i, j, a in states.tolist():
        for x, y in combinations((i, j, a), 2):
            for clock in range(t if mixed else int(q[r]), int(q[r])+1):
                keys.append((r, clock, x, y))
    return keys


def checked(labeler, states, mixed):
    keys = requested(labeler.d['q'], states, mixed)
    measured = Counter()
    handles = []
    def counter(name):
        def hook(module, inputs, output):
            measured[name] += len(output)
            measured[name+'_batches'] += 1
        return hook
    for name, net in [('base', labeler.base), ('adapter', labeler.adapter)]:
        handles.append(net.register_forward_hook(counter(name)))
    try:
        with patch.object(A, 'terminal_table', side_effect=AssertionError('Dense table')), \
                patch.object(X, 'tables', side_effect=AssertionError('Dense tables')), \
                patch.object(F, 'pairs', side_effect=AssertionError('Pair enumeration')):
            out = labeler(states, mixed=mixed)
    finally:
        for h in handles:
            h.remove()
    assert out.counts['pools'] == len(states)
    assert out.counts['naive_forecasts'] == len(keys)
    assert out.counts['base_calls'] == len({(r, t) for r, t, _, _ in keys}) == measured['base']
    assert out.counts['forecasts'] == len(set(keys)) == measured['adapter']
    assert out.counts['unique_pairs'] == len({(r, i, j) for r, _, i, j in keys})
    for m in ('base_batches', 'adapter_batches'):
        assert measured[m] == out.counts[m]
    return out


class LabelTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(13)

    def test_every_synthetic_pool_both_schedules(self):
        package = synthetic()
        d = package[0]
        pools = [(r, t, i, j, t-4) for r, q in enumerate(d['q'].tolist())
                 for t in range(6, q+1) for i, j in combinations(range(t-4), 2)]
        states = torch.tensor(pools[::-1]+pools[:3])
        reference = exhaustive(package, states)
        labeler = S.FixedSurvivors(*package, row_batch=2, chunk=7)
        for mixed in (True, False):
            result = checked(labeler, states, mixed)
            costs, probabilities, _ = reference[mixed]
            torch.testing.assert_close(result.costs, costs, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(result.probabilities, probabilities, atol=1e-4, rtol=1e-5)
            self.assertFalse(result.probabilities.requires_grad)

    def test_ties_and_noncontiguous_repeated_requests(self):
        package = synthetic()
        package[-1].head[-1].weight.zero_()
        labeler = S.FixedSurvivors(*package, row_batch=1, chunk=1)
        states = torch.tensor([[1, 8, 0, 1, 4], [0, 6, 0, 1, 2],
                               [1, 6, 0, 1, 2], [1, 8, 0, 1, 4]])
        for mixed in (False, True):
            result = checked(labeler, states, mixed)
            torch.testing.assert_close(result.probabilities, torch.full((len(states), 3), 1/3))
            self.assertLess(result.counts['forecasts'], result.counts['naive_forecasts'])

    def test_terminal_source_matches_original_override(self):
        package = synthetic()
        d, y = package[:2]
        states = [[1, 7, 0, 1, 3], [1, 8, 0, 3, 4]]
        label = S.FixedSurvivors(*package)
        before = [label(states, mixed=m).costs for m in (False, True)]
        y['y'][1, d['q'][1]] += 1.
        y['squared'][1, d['q'][1]] += 1.
        for expected, mixed in zip(before, (False, True)):
            torch.testing.assert_close(label(states, mixed=mixed).costs, expected, atol=0, rtol=0)

    def test_reject_wrong_data_and_illegal_frames(self):
        package = synthetic()
        with self.assertRaises(ValueError):
            S.FixedSurvivors(dict(package[0], hidden=torch.tensor(1)), *package[1:])
        labeler = S.FixedSurvivors(*package)
        for state in [[-1, 6, 0, 1, 2], [0, 7, 0, 1, 3], [1, 6, 0, 0, 2], [1, 6, 0, 1, 3]]:
            with self.assertRaises(ValueError):
                labeler([state], mixed=True)


def training_prefix(version='v5b', seed=17, rows=8):
    """Opt-in tiny train-only reference on local A6 assets, outside ordinary unit tests."""
    S.R.guards()
    work = Path('build/acquisition_crossover_local_20261212')
    d, y, b, base, adapter = S.training_package(work, version, seed)
    package = ({k:v[:rows] for k, v in d.items()}, {k:v[:rows] for k, v in y.items()}, b, base, adapter)
    sample = torch.as_tensor(X.W.sample(package[0], None, np.random.default_rng(A.SEEDS[seed])))
    labeler = S.FixedSurvivors(*package)
    sparse = {mixed:checked(labeler, sample, mixed) for mixed in (False, True)}
    options = exhaustive(package, sample)
    for mixed, (costs, probs, size) in options.items():
        actual = sparse[mixed]
        torch.testing.assert_close(actual.costs, costs, atol=5e-6, rtol=0)
        delta = (actual.probabilities-probs).abs()
        flips = int((actual.probabilities.argmax(1) != probs.argmax(1)).sum())
        print(version, 'mixed' if mixed else 'terminal', actual.counts, 'dense', size,
              'max cost error', float((actual.costs-costs).abs().max()),
              'max probability error', float(delta.max()), 'mean probability error', float(delta.mean()),
              'flips', flips, 'min population SD', float(costs.std(1, unbiased=False).min()))


if __name__ == '__main__':
    unittest.main()
