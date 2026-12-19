"""G2 exact reference, action-cost sampling, survival and policy update checks."""
import unittest

import numpy as np
import torch

from scripts.train_scorer import room_credit_estimators as G


class CreditEstimators(unittest.TestCase):
    def setUp(self):
        f = np.random.default_rng(17).normal(size=(6, 15, 12)).astype(np.float32)
        self.b, self.x = G.D.graph(f)
        gen = torch.Generator().manual_seed(53)
        self.c = [torch.rand(6, int(b.max())+1, generator=gen) for b in self.b]
        self.m = G.D.selector(49, 17)

    @torch.no_grad()
    def test_costs(self):
        features, scores, q, sampled, trace = G.label(self.m, self.x, self.b, self.c, 17)
        self.assertEqual(trace['sampled_pools'], 6*3*4*36)
        self.assertEqual(features.shape, (6, 9, 3, 49))
        self.assertEqual(q.shape, scores.shape)
        torch.testing.assert_close(sampled[:, -1], q[:, -1])
        parts = self.x.split([len(b) for b in self.b], 1)
        nodes, _, _ = G.prefixes(self.m, parts, self.b, 17)
        prices = [w * c for w, c in zip(G.F.weights('mixed'), self.c)]
        draws = G.rollout(self.m, parts, self.b, prices, nodes, 47, k=384)
        self.assertLess((draws - q).abs().mean().item(), .012)

    def test_kl(self):
        p = torch.tensor([[.3, .6, .1]], dtype=torch.float64)
        q = torch.tensor([[.4, .36, .58]], dtype=torch.float64)
        target = G.energy_target(p.log(), q)
        torch.testing.assert_close(G.energy_target(p.log(), q + 3.), target)
        optimality = q + G.TAU*(target.log() - p.log())
        torch.testing.assert_close(G.center(optimality), torch.zeros_like(q))
        torch.testing.assert_close(G.energy_target(p.log(), torch.zeros_like(q)), p)

    def test_survival(self):
        logits = torch.zeros(6, 165, 3)
        torch.testing.assert_close(G.survival(logits, self.b), torch.full((6,), (2/3)**8))
        logits[..., 2] = 100.
        torch.testing.assert_close(G.survival(logits, self.b), torch.ones(6))
        logits[..., 0] = 200.
        torch.testing.assert_close(G.survival(logits, self.b), torch.zeros(6))

    def test_errors(self):
        truth = torch.tensor([[[1., 1., 2.]]])
        good = G.errors(truth + 5., truth)
        self.assertEqual(good['relative_mae'].item(), 0.)
        self.assertEqual(good['valid'].item(), 2)
        self.assertEqual(good['correct'].item(), 2.)
        self.assertEqual(G.errors(truth*0., truth)['correct'].item(), 1.)


if __name__ == '__main__':
    unittest.main()
