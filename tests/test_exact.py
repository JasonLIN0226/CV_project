import unittest
import torch

from retention.methods.exact import exact_risk


class ExactRiskTests(unittest.TestCase):
    def test_distinct_feedback_times_and_budgets(self):
        for budget in (1, 2, 3):
            w = torch.tensor([[0., .5], [.2, 0.], [.8, .5]], dtype=torch.double)
            theta = torch.tensor([.2, -.1, .3], dtype=torch.double, requires_grad=True)

            def logits(ids, t, pools):
                return theta[t, None] * pools

            def cost(ids, t, states):
                self.assertTrue((w[t, ids] > 0).all())
                return states.sum(1) * (ids + 1)

            def brute(r, t, kept):
                if t == len(w):
                    return 0
                pool = kept + [budget+t]
                p = torch.softmax(theta[t]*torch.tensor(pool, dtype=torch.double), 0)
                result = 0
                for j, prob in enumerate(p):
                    pair = pool[:j] + pool[j+1:]
                    result += prob*(w[t,r]*sum(pair)*(r+1) + brute(r,t+1,pair))
                return result

            truth = torch.stack([brute(r, 0, list(range(budget))) for r in range(2)])
            estimate = exact_risk(logits, cost, torch.arange(2), w, budget=budget)
            torch.testing.assert_close(estimate, truth)
            a = torch.autograd.grad(estimate.sum(), theta)[0]
            b = torch.autograd.grad(truth.sum(), theta)[0]
            torch.testing.assert_close(a, b)

    def test_final_query_has_gradient_at_first_write(self):
        param = torch.zeros(4, requires_grad=True)
        res = exact_risk(lambda r, t, pool: param[t, None]*pool,
                         lambda r, t, kept: kept.sum(-1),
                         torch.arange(2),torch.tensor([0.,0.,0.,1.]),budget=2)
        self.assertTrue(torch.autograd.grad(res.sum(),param)[0][0].abs() > 0)
