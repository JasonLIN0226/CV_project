"""Short exact checks for D1 weighting and D2 query-only sampling."""
import unittest

import numpy as np
import torch

from scripts.train_scorer import room_feedback_density as F


class FeedbackDensity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = np.random.default_rng(17).normal(size=(3, 15, 12)).astype(np.float32)
        cls.branches, cls.x = F.D.graph(data)
        gen = torch.Generator().manual_seed(53)
        cls.costs = [torch.rand(3, int(b.max()) + 1, generator=gen) for b in cls.branches]
        cls.ix = torch.arange(3)
        F.D.check_tree(cls.branches)

    def test_sampling(self):
        w = F.weights('mixed')
        for k in F.SAMPLED:
            for proposal in (F.weights('uniform'), w):
                y = F.sample(w, proposal, 25000, k, torch.Generator().manual_seed(31))
                torch.testing.assert_close(y.mean(0), w, atol=.025, rtol=0.)
                if torch.equal(w, proposal):
                    torch.testing.assert_close(y.sum(1), torch.ones(len(y)))
        with self.assertRaises(ValueError):
            F.sample(w, F.weights('terminal'), 3, 1, torch.Generator())

    def test_weights_and_gradients(self):
        logits = F.forward(F.D.selector(49, 17), self.x)
        clocks = F.clock_losses(logits, self.branches, self.costs)
        for arm in F.ARMS:
            w = F.weights(arm)
            torch.testing.assert_close(w.sum(), torch.tensor(1.))
            sampled = F.sample(w, w, 3, int(arm[1:]), torch.Generator()) if arm.startswith('k') else w
            truth = (clocks * sampled).sum(-1)
            got = F.D.risk(logits, self.branches, F.prices(self.costs, self.ix, sampled))
            torch.testing.assert_close(truth, got)
            actual, expected = [torch.autograd.grad(v.sum(), logits, retain_graph=True)[0]
                                for v in (got, truth)]
            torch.testing.assert_close(actual, expected)
        t = F.weights('event').nonzero().flatten() + F.H.FIRST
        self.assertEqual(t.tolist(), [10, 14])
        for t in range(F.N):
            gradient = torch.autograd.grad(clocks[:, t].sum(), logits, retain_graph=True)[0]
            blocks = gradient.split([len(b) for b in self.branches], dim=1)
            self.assertTrue(all(v.abs().max() > 0 for v in blocks[:t+1]))
            self.assertTrue(all(v.abs().max() == 0 for v in blocks[t+1:]))

    def test_noise(self):
        model = F.D.selector(49, 17)
        result = F.noise(model.state_dict(), 17, self.x, self.branches, self.costs, self.ix)
        trace = result['by_k']['k1']['trace']
        self.assertGreater(trace, 0.)
        for k in F.SAMPLED:
            row = result['by_k'][f'k{k}']
            self.assertEqual(row['trace'], trace/k)
            self.assertTrue(.2 < row['empirical_mse']/row['trace'] < 3.)


if __name__ == '__main__':
    unittest.main()
