import math
import unittest

import numpy as np
import torch

from scripts.aggregate_results import acquisition_pusht_crossover as R
from scripts.train_scorer import acquisition_pusht_crossover as X
from scripts.train_scorer.acquisition_pusht_test import artificial, InputTests

A, F = X.A, X.F


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.d, self.b = artificial()
        self.q = self.d["q"]
        self.ix = torch.arange(4)
        self.cost = {t: torch.rand(4, math.comb(t-A.R+1, 2)) for t in range(F.FIRST, 9)}
        self.model = F.R.Scorer(hidden=16)

    def test_all_queries(self):
        base, adapter = A.Reader(), A.Reader(True)
        torch.nn.init.normal_(adapter.head[-1].weight, std=.05)
        y = {name: self.d[name][:, None].expand(-1, 9, *self.d[name].shape[1:])
             for name in ("y", "squared")}
        terminal = A.terminal_table(self.d, self.b, base, adapter)[0].mean(-1)
        costs, meta = X.tables(self.d, y, self.b, base, adapter, terminal)
        self.assertEqual(meta["queries"], 10)
        for row, end in enumerate(self.q.tolist()):
            for t in range(F.FIRST, end+1):
                i, j = F.pairs(t-A.R+1, self.q.device)
                idx = torch.stack((i, j), 1)
                mask = torch.ones_like(idx, dtype=torch.bool)
                r = torch.full((len(i),), row, device=self.q.device)
                q = torch.full_like(r, t)
                ctx = A.context(self.d, r, q)
                prediction = base(ctx) + adapter(ctx, A.slots(self.d, r, q, idx, mask), mask)
                direct = A.mse(prediction, y["y"][row, t], y["squared"][row, t], self.b).mean(-1)
                torch.testing.assert_close(costs[t][row], direct)
        self.assertEqual(len(X.evaluate(self.model, self.d, costs)["early"]), 4)

    def test_held(self):
        for mixed in (False, True):
            held = X.held_costs(self.q, self.cost, mixed)
            for r, q in enumerate(self.q.tolist()):
                for t in range(F.FIRST, q+1):
                    for k in range(self.cost[t].size(1)):
                        expected = self.cost[q][r, k]
                        if mixed:
                            expected = .5*expected + .5*sum(self.cost[u][r, k] for u in range(t, q))/(q-F.FIRST)
                        torch.testing.assert_close(held[t][r, k], expected)

    def test_expected_loss(self):
        for mixed in (False, True):
            def visit(r, t, mem):
                if t > self.q[r]:
                    return 0.
                pool = mem + [t-A.R]
                x = A.features(self.d, torch.tensor([r]), torch.tensor([t]), torch.tensor([pool]))
                policy = self.model(x)[0].softmax(-1)
                loss = 0.
                for k in range(3):
                    keep = pool[:k]+pool[k+1:]
                    w = (.5 if mixed else 1.) if t == self.q[r] else (.5/(self.q[r]-F.FIRST) if mixed else 0.)
                    loss = loss + policy[k]*(w*self.cost[t][r, F.pair_id(*keep)]+visit(r, t+1, keep))
                return loss
            truth = torch.stack([visit(r, F.FIRST, [0, 1]) for r in range(4)])
            result = X.risk(self.model, self.d, self.cost, self.ix, mixed)
            torch.testing.assert_close(result, truth)
            g = [torch.autograd.grad(x.sum(), tuple(self.model.parameters())) for x in (result, truth)]
            for actual, expected in zip(*g):
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_warm(self):
        held = X.held_costs(self.q, self.cost, False)
        terminal = held[F.FIRST].new_zeros(4, 10)
        for r, t in enumerate(self.q.tolist()):
            terminal[r, :self.cost[t].size(1)] = self.cost[t][r]
        expected, _ = X.W.warm(self.d, terminal, 113)
        actual, pools, _ = X.supervise(self.d, held, 113)
        for a, b in zip(actual.parameters(), expected.parameters()):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        labels = F.targets(held, pools)
        self.assertEqual(X.ce_fit(actual, self.d, pools, labels, 113, len(pools)+1, 30), 2)

    def test_interaction(self):
        draws = np.random.default_rng(65433).integers(0, 32, (200, 32))
        x = {arm: np.ones((3, 32)) for arm in R.ARMS}
        x["terminal_mixed_CE"] += .25
        x["mixed_terminal_DP"] -= .125
        results = R.contrasts(x, draws)
        self.assertEqual(results["effects"]["feedback_final"]["lo"], .25)
        self.assertEqual(results["effects"]["interaction"]["hi"], -.375)
        self.assertEqual(results["cells"]["mixed_terminal"]["B0_DP"]["diff"], .125)
        self.assertEqual(results["cells"]["terminal_mixed"]["B0_CE"]["diff"], -.25)


if __name__ == "__main__":
    unittest.main()
