"""Check compute, replay, shuffle continuation and truncation on short CPU traces."""
import copy
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import optimization_pusht_continue as C
import test_pusht_exact_dp as previous


class TestContinuation(unittest.TestCase):
    def setUp(self):
        self.case = previous.PushTExactDPTest()
        self.case.setUp()

    def test_budget_counts_actual_linear_graphs(self):
        model = C.F.R.Scorer()
        layers = [layer for layer in model.modules() if isinstance(layer, torch.nn.Linear)]
        products = [layer.weight.numel() * (2 if i == 0 else 3) for i, layer in enumerate(layers)]
        for last in (C.F.FIRST, 9, 56):
            match = C.budget(dict(train=2880, scored_training_pools=1, scored_prefix_pools=0), last)
            dp = sum((n + 1) * sum(products[:-1]) + 3 * math.comb(n, 2) * products[-1]
                     for n in range(2, last - C.F.P.R + 1))
            self.assertEqual(match['target_mac'], dp * 2880 * 30)
            self.assertEqual(match['pool_mac'], 3 * sum(products))
            self.assertEqual(match['warm_mac'], match['pool_mac'])
            self.assertLessEqual(2 * abs(match['target_mac'] - match['actual_mac']), match['pool_mac'])

    def test_from_current_weights_after_thirty_shuffles(self):
        c = self.case
        states = torch.tensor([[row, 6, 0, 1, 2] for row in range(5)])
        labels = C.F.targets(c.costs, states)
        model = copy.deepcopy(c.model)
        history = C.continue_fit(model, c.d, states, labels, 29, 7)
        self.assertEqual([e['pools'] for e in history], [5, 2])
        optimizer = torch.optim.AdamW(c.model.parameters(), lr=.001, weight_decay=.0001)
        gen = torch.Generator().manual_seed(29)
        orders = [torch.randperm(5, generator=gen) for _ in range(32)]
        x = C.F.features(c.d, states[:, 0], states[:, 1], states[:, 2:])
        for batch in (orders[30], orders[31][:2]):
            optimizer.zero_grad(set_to_none=True)
            loss = -(labels[batch] * c.model(x[batch]).log_softmax(-1)).sum(-1).mean()
            loss.backward()
            optimizer.step()
        for expected, actual in zip(c.model.parameters(), model.parameters()):
            self.assertTrue(torch.equal(expected, actual))

    def test_replay_rejects_changed_checkpoint(self):
        c = self.case
        data = {k: v.numpy() for k, v in c.d.items()}
        ids = np.arange(2)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'costs').mkdir()
            for t, table in c.costs.items():
                torch.save(torch.stack((table, table), -1), directory / 'costs' / f'{t}.pt')
            costs = C.F.held_costs(directory, c.d['q'], True)
            rng = np.random.default_rng(17)
            chunks, sizes = [], []
            for rnd in range(3):
                sample = (C.F.behavior_states(data, ids, rng) if rnd == 0 else
                          C.F.own_states(c.d, torch.as_tensor(ids), model, rng))
                chunks.append(torch.as_tensor(sample))
                states = torch.cat(chunks)
                labels = C.F.targets(costs, states)
                model = C.F.fit(c.d, states, labels, 17, 30)
                sizes.append(len(states))
            teacher = dict(objective='dense', states=sizes, host='original')
            checkpoint = model.state_dict()
            _, replayed, targets = C.replay(directory, data, c.d, ids, 17, teacher, checkpoint)
            self.assertTrue(torch.equal(states, replayed))
            self.assertTrue(torch.equal(labels, targets))
            checkpoint['head.2.bias'] += 1.
            with self.assertRaisesRegex(ValueError, 'replay did not reproduce'):
                C.replay(directory, data, c.d, ids, 17, teacher, checkpoint)


if __name__ == '__main__':
    unittest.main()
