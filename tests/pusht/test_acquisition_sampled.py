import math
import unittest

import torch

from scripts.train_scorer import acquisition_sampled as S
from scripts.train_scorer.acquisition_pusht_test import artificial


class SampledTest(unittest.TestCase):
    def test_integrated_gradient(self):
        self.assertLess(S.exact_check(), 1e-12)

    def test_first_last_and_inverse_cdf(self):
        logits = torch.zeros(1, 1, 3, requires_grad=True)
        price = torch.tensor([[1., 2., 3.]])
        branch = torch.tensor([[2, 1, 0]])
        uniform = torch.tensor([[[0., .4, .999]]])
        objective, loss, _ = S.estimate([(logits, branch, price)], uniform)
        torch.testing.assert_close(loss, torch.tensor([[3., 2., 1.]]))
        grad = torch.autograd.grad(objective, logits)[0]
        torch.testing.assert_close(grad, torch.tensor([[[.5, 0., -.5]]]))
        with self.assertRaises(ValueError):
            S.estimate([(logits, branch, price)], uniform[:, :, :1])

    def test_padded_ragged_paths(self):
        d, _ = artificial()
        model = S.F.R.Scorer(hidden=16)
        q, rows = d["q"], torch.arange(len(d["q"]))
        costs = {t: torch.rand(len(q), math.comb(t-S.A.R+1, 2))
                 for t in range(S.F.FIRST, 1+int(q.max()))}
        tape = torch.rand(len(costs), len(q), 16)
        score, losses, _ = S.surrogate(model, d, costs, rows, tape)
        ref = torch.autograd.grad(score.sum(), list(model.parameters()))
        padded = {t: torch.where(q[:, None] < t, 1.e5, c) for t, c in costs.items()}
        other, values, _ = S.surrogate(model, d, padded, rows, tape)
        grad = torch.autograd.grad(other.sum(), list(model.parameters()))
        torch.testing.assert_close(grad, ref)
        torch.testing.assert_close(losses, values)
        for r, stop in enumerate(q.tolist()):
            ix = rows[r:r+1]
            sub = {t: price for t, price in costs.items() if t <= stop}
            single, val, _ = S.surrogate(model, d, sub, ix, tape[:len(sub), ix])
            torch.testing.assert_close(val, losses[ix])
            torch.testing.assert_close(single, score[ix])

    def test_reward_to_go(self):
        logits = [torch.zeros(1, k, 3, requires_grad=True) for k in (1, 3)]
        branches = [S.A.DP.geometry(t, torch.device("cpu"))[-1] for t in (6, 7)]
        uniform = torch.tensor([[[0., .99]], [[.4, .4]]])
        early = torch.tensor([[1., 0., 0.]])
        late = torch.arange(6).float()[None]

        def grad(a, b):
            score, _, _ = S.estimate(zip(logits, branches, (a, b)), uniform)
            return torch.autograd.grad(score, logits)

        g1 = grad(early, torch.zeros_like(late))
        self.assertTrue(g1[0].abs().sum() > 0)
        torch.testing.assert_close(g1[1], torch.zeros_like(g1[1]))
        g2 = grad(torch.zeros_like(early), late)
        for g in g2:
            self.assertTrue(g.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
