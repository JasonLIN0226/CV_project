"""Verify PushT crossover label recomputation and exact trajectory feedback."""
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.train_scorer import optimization_pusht_crossover as X
from scripts.train_scorer import optimization_pusht as B
import test_pusht_exact_dp as exact


class TestCrossover(unittest.TestCase):
    def setUp(self):
        self.case = exact.PushTExactDPTest()
        self.case.setUp()

    def test_counterfactual_labels_at_fixed_pools(self):
        c = self.case
        states = torch.tensor([[3, 6, 0, 1, 2], [3, 7, 0, 2, 3], [3, 8, 0, 2, 4], [3, 9, 1, 2, 5]])
        before = X.records_digest(states)
        labels = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'costs').mkdir()
            for t, costs in c.costs.items():
                torch.save(torch.stack([costs, costs], -1), root / 'costs' / f'{t}.pt')
            for start in ('terminal', 'dense'):
                obj = X.alternate(start)
                self.assertEqual(X.alternate(obj), start)
                dense = obj == 'dense'
                table = X.F.held_costs(root, c.d['q'], dense)
                labels[obj] = X.F.targets(table, states)
                for idx, (row, t, i, j, a) in enumerate(states.tolist()):
                    q = c.d['q'][row].item()
                    expected = []
                    for u, v in [(j, a), (i, a), (i, j)]:
                        col = v*(v-1)//2 + u
                        loss = c.costs[q][row, col]
                        if dense:
                            loss = loss/2 + sum(c.costs[tick][row, col] for tick in range(t,q))/(2*(q-6))
                        expected.append(loss)
                    raw = torch.stack(expected)
                    ref = (-(raw-raw.mean())/raw.std(unbiased=False).clamp_min(1e-6)).softmax(-1)
                    torch.testing.assert_close(labels[obj][idx], ref, rtol=2e-5, atol=2e-6)
        self.assertEqual(X.records_digest(states), before)
        self.assertNotEqual(X.records_digest(states, labels['terminal']), X.records_digest(states, labels['dense']))
        torch.testing.assert_close(labels['terminal'][-1], labels['dense'][-1])

    def test_dp_from_same_weights_both_objectives(self):
        c = self.case
        initial = {k: p.clone() for k, p in c.model.state_dict().items()}
        for dense in (False, True):
            actual = B.risk(c.model, c.d, c.costs, c.rows, dense, 1.)
            brute = torch.stack([c.enumerate_risk(r, dense) for r in c.rows])
            torch.testing.assert_close(actual, brute, rtol=2e-6, atol=1e-6)
            params = tuple(c.model.parameters())
            for dp, ref in zip(torch.autograd.grad(actual.mean(), params),
                               torch.autograd.grad(brute.mean(), params)):
                torch.testing.assert_close(dp, ref, rtol=1e-4, atol=1e-6)
            for k, p in c.model.state_dict().items():
                self.assertTrue(torch.equal(p, initial[k]))

    def test_pool_digest_rejects_permutation(self):
        states = torch.tensor([[1, 6, 0, 1, 2], [2, 6, 0, 1, 2]])
        self.assertNotEqual(X.records_digest(states), X.records_digest(states.flip(0)))


if __name__ == '__main__':
    unittest.main()
