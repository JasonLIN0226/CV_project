"""Numerical and causal checks for the general on-policy memory sampler."""
import unittest

import torch

from bounded_memory.methods.sampled_risk import greedy_memory, sampled_risk
from scripts.train_scorer import acquisition_sparse as sparse
from scripts.train_scorer.acquisition_pusht_test import artificial


class SampledRiskTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(135)

    def test_agreement_with_specialized_two_slot_training(self):
        a, f = sparse.A, sparse.F
        raw, basis = artificial()
        d = {k:raw[k] for k in sparse.INPUTS}
        rows = torch.tensor([2, 1, 2])
        self.assertTrue((d['q'][rows] == 8).all())
        targets = torch.randn(len(d['q']), 9, 2, basis['mean'].numel())
        y = dict(y=targets @ basis['basis'], squared=targets.square().sum(-1))
        base, adapter = a.Reader(), a.Reader(True)
        torch.nn.init.normal_(adapter.head[-1].weight, std=.15)
        model = f.R.Scorer(hidden=16)
        tape = torch.rand(3, len(rows), 16)

        def logits(ids, times, pool):
            return model(a.features(d, ids, times+f.FIRST, pool))

        def cost(ids, times, memory):
            self.assertFalse(torch.is_grad_enabled())
            clock = times+f.FIRST
            view = a.context(d, ids, clock)
            mask = torch.ones_like(memory, dtype=torch.bool)
            slots = a.slots(d, ids, clock, memory, mask)
            coeff = base(view)+adapter(view, slots, mask)
            return a.mse(coeff, y['y'][ids, clock], y['squared'][ids, clock], basis).mean(-1)

        for mixed in (False, True):
            original = sparse.SparseBatch(d, y, basis, base, adapter, mixed=mixed)
            obj, risk, logp = original.estimate(model, rows, tape)
            expected = torch.autograd.grad(obj.mean(), tuple(model.parameters()))
            weights = torch.tensor([.25, .25, .5] if mixed else [0., 0., 1.])
            result = sampled_risk(logits, cost, rows, weights, budget=2, paths=16, tape=tape)
            actual = torch.autograd.grad(result.loss.mean(), tuple(model.parameters()))
            torch.testing.assert_close(result.log_prob, logp)
            torch.testing.assert_close(result.returns[0], risk)
            torch.testing.assert_close(result.loss, risk.mean(1))
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            self.assertGreater(sum(g.abs().sum() for g in actual), 1e-6)
            self.assertEqual(original.counts['sampled_queries'], result.sampled_queries)
            self.assertEqual(original.counts['reader_calls'], result.forecasts)
            self.assertFalse(result.returns.requires_grad or result.log_prob.requires_grad)
            _, memory, _ = original.greedy(model, rows)
            actual_memory = greedy_memory(logits, rows, budget=2, steps=3)
            torch.testing.assert_close(actual_memory, memory[:, -1])

    def test_chronological_paths_queries_and_deployment(self):
        for b in (1, 4, 8, 72):
            rows = torch.tensor([17, 12])
            steps, k = 12, 4
            weights = torch.arange(1, steps+1).float()[:, None].repeat(1, 2)
            weights[::2, 0] = 0
            weights[1::2, 1] = 0
            draws = torch.rand(steps, len(rows), k)
            forecasted = []
            params = torch.zeros(b+1, requires_grad=True)

            def logits(ids, times, pool):
                self.assertTrue((pool[:, -1] == times+b).all())
                self.assertTrue((pool[:, 1:] > pool[:, :-1]).all())
                return params.expand(len(ids), -1)

            def cost(ids, times, kept):
                forecasted.extend(zip(ids.tolist(), times.tolist(), map(tuple, kept.tolist())))
                return kept.float().mean(1)

            result = sampled_risk(logits, cost, rows, weights, budget=b, paths=k, tape=draws)
            expected, requested = [], set()
            for i, row in enumerate(rows.tolist()):
                paths = []
                for j in range(k):
                    keep = list(range(b))
                    path = []
                    for t in range(steps):
                        keep.append(t+b)
                        keep.pop(int(draws[t, i, j]*(b+1)))
                        if weights[t, i] > 0:
                            requested.add((row, t, tuple(keep)))
                        path.append(weights[t, i]*sum(keep)/b)
                    paths.append(torch.stack([sum(path[t:]) for t in range(steps)]))
                expected.append(torch.stack(paths))
            torch.testing.assert_close(result.returns, torch.stack(expected).permute(2, 0, 1))
            self.assertEqual(result.sampled_queries, k*int(weights.count_nonzero()))
            self.assertEqual(len(requested), result.forecasts)
            self.assertEqual(set(forecasted), requested)
            self.assertEqual(len(forecasted), len(requested))
            uncached = sampled_risk(logits, cost, rows, weights, budget=b, paths=k, tape=draws,
                                    deduplicate=False)
            self.assertEqual(uncached.forecasts, uncached.sampled_queries)
            torch.testing.assert_close(uncached.returns, result.returns)
            torch.testing.assert_close(torch.autograd.grad(uncached.loss.mean(), params),
                                       torch.autograd.grad(result.loss.mean(), params))
            final = greedy_memory(logits, rows, budget=b, steps=steps)
            torch.testing.assert_close(final, torch.arange(steps, steps+b).expand(len(rows), -1))

    def test_terminal_credit_to_every_earlier_decision(self):
        steps = 11
        params = torch.zeros(steps, 2, dtype=torch.float64, requires_grad=True)
        frame_error = torch.tensor(2., requires_grad=True)
        draws = torch.tensor([[[.25, .75]]]).expand(steps, 1, 2)

        def terminal(ids, times, kept):
            self.assertTrue((times == steps-1).all())
            return (kept[:, 0] == steps)*frame_error

        result = sampled_risk(lambda i, t, p:params[t], terminal, torch.tensor([7]),
                              torch.arange(steps) == steps-1, budget=1, paths=2, tape=draws)
        torch.testing.assert_close(result.returns, torch.tensor([2., 0.]).expand(steps, 1, 2))
        self.assertEqual(result.forecasts, 2)
        result.loss.sum().backward()
        self.assertIsNone(frame_error.grad)
        torch.testing.assert_close(params.grad, params.new_tensor([1., -1.]).expand(steps, 2))

    def test_no_credit_for_decisions_after_query(self):
        steps = 5
        params = torch.zeros(steps, 2, requires_grad=True)
        tape = torch.tensor([[[.25, .75]]]).expand(steps, 1, 2)
        result = sampled_risk(lambda i, t, p:params[t], lambda i, t, m:m[:, 0].float(),
                              torch.tensor([0]), torch.arange(steps) == 2, budget=1, paths=2, tape=tape)
        result.loss.sum().backward()
        torch.testing.assert_close(params.grad[:3], torch.tensor([[1.5, -1.5]]).expand(3, -1))
        torch.testing.assert_close(params.grad[3:], torch.zeros_like(params.grad[3:]))

    def test_generator_and_invalid_inputs(self):
        rows, weights = torch.tensor([0]), torch.ones(4)
        def run(**kw):
            return sampled_risk(lambda i, t, p:p.float(), lambda i, t, m:m[:, 0].float(),
                                rows, weights, **kw)
        state = torch.random.get_rng_state()
        a, b = (run(budget=4, generator=torch.Generator().manual_seed(42)) for _ in range(2))
        torch.testing.assert_close(a.log_prob, b.log_prob)
        torch.testing.assert_close(a.returns, b.returns)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        for kw in (dict(budget=0), dict(budget=1, paths=1), dict(budget=3, tape=torch.ones(4, 1, 4)),
                   dict(budget=1, tape=torch.zeros(2, 2, 2))):
            with self.assertRaises(ValueError):
                run(**kw)


if __name__ == '__main__':
    unittest.main()
