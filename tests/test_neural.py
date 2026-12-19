"""Synthetic-only tests of two-slot causal retention, gradients and resource pairing."""

from itertools import combinations, product
import math
import unittest

import torch

from retention.methods import neural as P
from retention.methods.sampled_risk import greedy_memory, sampled_risk


def compare_grad(a, b, model):
    params = tuple(model.parameters())
    g, h = torch.autograd.grad(a, params), torch.autograd.grad(b, params)
    for u, v in zip(g, h):
        torch.testing.assert_close(u, v, atol=2.0e-12, rtol=1.0e-11)


def all_paths(model, x, c, temp):
    """Exhaustive path probabilities and uniforms strictly inside the chosen CDF bins."""
    paths = list(product(range(3), repeat=len(x) - 2))
    weights, prices, draws = [], [], []
    for actions in paths:
        old = [0, 1]
        w = 1.0
        path = []
        for t, d in enumerate(actions, 2):
            pool = old + [t]
            logits = model(x[pool], t)
            p = (logits / temp).softmax(-1)
            w = w * p[d]
            path.append((p[:d].sum() + 0.5 * p[d]).detach())
            old = [i for j, i in enumerate(pool) if j != d]
        weights.append(w)
        prices.append(c[tuple(old)])
        draws.append(torch.stack(path))
    return torch.stack(weights), torch.stack(prices), torch.stack(draws)


def fixture(n=3, t=5, d=3):
    g = torch.Generator().manual_seed(847)
    x = torch.randn(n, t, d, dtype=torch.double, generator=g)
    c = torch.randn(n, t, t, dtype=torch.double, generator=g)
    c[:, torch.ones(t, t, dtype=torch.bool).tril()] = float("nan")
    return x, c


class TestNeuralPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(789)
            self.model = P.Policy(3, 7).double()

    def test_graph_has_every_pool_once(self):
        for t in range(3, 17):
            g = P.graph(t)
            self.assertEqual(len(g.pools), math.comb(t, 3))
            self.assertEqual(len(g.pairs), math.comb(t, 2))
            self.assertEqual(sorted(map(tuple, g.pools.tolist())), list(combinations(range(t), 3)))
            self.assertEqual(g.counts, tuple(math.comb(k, 2) for k in range(2, t)))
            for pool, next_pair in zip(g.pools.tolist(), g.next_pair):
                self.assertEqual(
                    g.pairs[next_pair].tolist(), [pool[:drop] + pool[drop + 1 :] for drop in range(3)]
                )

    def test_terminal_gradient_sums_all_later_choices(self):
        x, c = fixture(t=6)
        for temp in (0.42, 1.0):
            expected = []
            for row, table in zip(x, c):
                w, u, _ = all_paths(self.model, row, table, temp)
                self.assertAlmostEqual(float(w.detach().sum()), 1.0, places=12)
                expected.append((w * u).sum())
            ref = torch.stack(expected)
            current = P.exact_cost(self.model, x, c, temperature=temp)
            torch.testing.assert_close(current, ref, atol=1e-12, rtol=0.0)
            compare_grad(current.mean(), ref.mean(), self.model)

    def test_every_sampled_path_pair_has_correct_credit_in_expectation(self):
        x, c = fixture(n=1, t=5)
        p, prices, draws = all_paths(self.model, x[0], c[0], 0.8)
        pair_ids = torch.cartesian_prod(torch.arange(len(p)), torch.arange(len(p)))
        prob = p.detach()[pair_ids].prod(1)
        tape = draws[pair_ids].permute(2, 0, 1)
        losses = P.sampled_loss(
            self.model,
            x.expand(len(prob), -1, -1),
            c.expand(len(prob), -1, -1),
            temperature=0.8,
            paths=2,
            tape=tape,
        )
        torch.testing.assert_close(losses, prices[pair_ids].mean(1))
        exact = P.exact_cost(self.model, x, c, temperature=0.8).sum()
        torch.testing.assert_close(exact, prob @ losses, atol=1e-12, rtol=0.0)
        compare_grad(exact, prob @ losses, self.model)

    def test_supervision_uses_all_three_fixed_survivor_costs_at_every_node(self):
        x, c = fixture()
        terms = []
        for i, j, k in combinations(range(x.shape[1]), 3):
            lp = (self.model(x[:, [i, j, k]], k) / 0.9).log_softmax(-1)
            y = torch.stack([c[:, j, k], c[:, i, k], c[:, i, j]], 1)
            target = torch.softmax(-y / 0.6, 1)
            terms.append(-(target * lp).sum(1))
        want = torch.stack(terms).mean(0)
        got = P.ce_loss(self.model, x, c, beta=0.6, temperature=0.9)
        torch.testing.assert_close(got, want, atol=1e-12, rtol=0.0)
        compare_grad(want.mean(), got.mean(), self.model)

    def test_greedy_trace_is_irreversible_and_prefix_causal(self):
        x, _ = fixture(n=4, t=10)
        before = P.greedy(self.model, x, trace=True)
        alternate = x.clone()
        alternate[:, 6:] *= -9.0
        other = P.greedy(self.model, alternate, trace=True)
        torch.testing.assert_close(before[:, :5], other[:, :5])
        torch.testing.assert_close(P.greedy(self.model, x[:, :6]), before[:, 4])
        old = x[:, :2]
        for t in range(2, x.shape[1]):
            old, drop = self.model.step(old, x[:, t], t)
            for i in range(len(x)):
                pool = before[i, t - 2].tolist() + [t]
                pool.pop(drop[i].item())
                self.assertEqual(pool, before[i, t - 1].tolist())
                torch.testing.assert_close(old[i], x[i, pool])
        torch.testing.assert_close(before[:, -1], P.greedy(self.model, x))

    def test_ties_and_no_overflow_at_deployment(self):
        m = self.model
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
        x, c = fixture()
        self.assertEqual(P.greedy(m, x[:, :2]).tolist(), [[0, 1]] * 3)
        self.assertEqual(P.greedy(m, x).tolist(), [[3, 4]] * 3)
        torch.testing.assert_close(
            P.exact_cost(m, x[:, :3], c[:, :3, :3]), (c[:, 0, 1] + c[:, 0, 2] + c[:, 1, 2]) / 3.0
        )

    def test_only_visited_terminal_pairs_are_queried(self):
        x, c = fixture(n=3, t=12)
        tape = torch.zeros(10, 3, 5, dtype=torch.double)
        reads = []

        def price(ids, kept):
            self.assertFalse(torch.is_grad_enabled())
            reads.append((ids.tolist(), kept.tolist()))
            return c[ids, kept[:, 0], kept[:, 1]]

        loss = P.sampled_loss(self.model, x, price, paths=5, tape=tape)
        self.assertEqual(reads, [([0, 1, 2], [[10, 11]] * 3)])
        torch.testing.assert_close(loss, c[:, 10, 11])
        sparse = torch.full_like(c, float("nan"))
        sparse[:, 10, 11] = c[:, 10, 11]
        again = P.sampled_loss(self.model, x, sparse, paths=5, tape=tape)
        torch.testing.assert_close(loss, again)

    def test_only_policy_receives_gradients(self):
        x, c = fixture()
        x.requires_grad_()
        c.requires_grad_()
        a = P.sampled_loss(self.model, x, c, paths=3, generator=torch.Generator().manual_seed(8))
        (P.ce_loss(self.model, x, c) + P.exact_cost(self.model, x, c) + a).mean().backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(c.grad)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))

    def test_leading_shapes_and_cost_boundaries(self):
        x, c = fixture(n=6)
        many = x.view(2, 3, 5, 3)
        tables = c.reshape(2, 3, 5, 5)
        self.assertEqual(P.greedy(self.model, many).shape, (2, 3, 2))
        self.assertEqual(P.greedy(self.model, many, trace=True).shape, (2, 3, 4, 2))
        expected = P.exact_cost(self.model, x, c).view(2, 3)
        for data in (tables, c):
            torch.testing.assert_close(P.exact_cost(self.model, many, data), expected)
        for bad in (tables[:1], c.reshape(3, 2, 5, 5), c[:, :3, :3], c.transpose(1, 2)):
            with self.assertRaises(ValueError):
                P.exact_cost(self.model, many, bad)
        with self.assertRaises(ValueError):
            P.fit(x, c, mode="imitation")
        with self.assertRaises(ValueError):
            P.fit(x, c, mode="invalid")
        with self.assertRaises(ValueError):
            P.ce_loss(self.model, x, c, beta=0.0)
        with self.assertRaises(ValueError):
            P.fit(x, c, mode="sampled", paths=1)

    def test_exact_and_imitation_updates_identical_for_identical_costs(self):
        x, c = fixture(n=5, t=8)
        other = torch.full_like(c, float("nan"))
        r = P.fit(x, c, mode="exact", epochs=2, seed=17, width=10)
        q = P.fit(x, other, mode="imitation", imitation_cost=c, epochs=2, seed=17, width=10)
        self.assertEqual(r.stats["final_sha256"], q.stats["final_sha256"])
        self.assertEqual(r.stats["loss"], q.stats["loss"])

    def test_compute_matched_runs_and_immutable_start(self):
        x, c = fixture(n=6, t=8)
        global_state = torch.random.get_rng_state().clone()
        models = P.compare(
            x.numpy(),
            c.numpy(),
            imitation_cost=-c,
            pretrain_epochs=1,
            epochs=3,
            batch_size=4,
            width=8,
            seed=29,
        )
        torch.testing.assert_close(global_state, torch.random.get_rng_state())
        start = models["b0"]
        self.assertEqual(P._digest(start.policy), start.stats["final_sha256"])
        self.assertEqual(start.stats["updates"], 2)
        self.assertEqual(set(models), {"b0", "ce", "exact", "sampled", "imitation"})
        hashes = set()
        for name in ("ce", "exact", "sampled", "imitation"):
            study = models[name]
            self.assertIsNot(study.policy, start.policy)
            s = study.stats
            self.assertEqual(s["updates"], 6)
            self.assertEqual(s["initial_sha256"], start.stats["final_sha256"])
            self.assertEqual(s["order_sha256"], models["ce"].stats["order_sha256"])
            self.assertEqual(s["scored_pools"], 18 * math.comb(8, 3))
            self.assertEqual(s["linear_macs"], s["scored_pools"] * (2 * 10 * 8 + 3 * (8 * 8 + 8 * 3)))
            hashes.add(s["final_sha256"])
        self.assertEqual(len(hashes), 4)

    def test_adaptive_paths_and_reproducible_lazy_batches(self):
        x, c = fixture(n=5, t=5)

        def lazy(ids, pairs):
            return c[ids, pairs[:, 0], pairs[:, 1]]

        opts = dict(mode="sampled", width=9, seed=43, epochs=2, batch_size=3)
        opt1 = P.fit(x, c, **opts)
        opt2 = P.fit(x, lazy, **opts)
        self.assertEqual(opt1.stats["final_sha256"], opt2.stats["final_sha256"])
        self.assertTrue(opt2.stats["callback"])
        self.assertEqual(opt1.stats["sampled_paths"], 33)
        self.assertEqual(opt1.stats["scored_pools"], 99)
        self.assertEqual(opt1.stats["dense_pools"], 100)
        self.assertLessEqual(opt1.stats["sampled_distinct_pair_reads"], 33)
        fixed = P.fit(x, lazy, paths=4, **opts)
        self.assertEqual(fixed.stats["sampled_paths"], 40)
        self.assertEqual(fixed.stats["scored_pools"], 120)


class TestSampledRisk(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(135)

    def test_chronological_paths_queries_and_deployment(self):
        for b in (1, 4, 8, 72):
            rows = torch.tensor([17, 12])
            steps, k = 12, 4
            weights = torch.arange(1, steps + 1).float()[:, None].repeat(1, 2)
            weights[::2, 0] = 0
            weights[1::2, 1] = 0
            draws = torch.rand(steps, len(rows), k)
            forecasted = []
            params = torch.zeros(b + 1, requires_grad=True)

            def logits(ids, times, pool):
                self.assertTrue((pool[:, -1] == times + b).all())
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
                        keep.append(t + b)
                        keep.pop(int(draws[t, i, j] * (b + 1)))
                        if weights[t, i] > 0:
                            requested.add((row, t, tuple(keep)))
                        path.append(weights[t, i] * sum(keep) / b)
                    paths.append(torch.stack([sum(path[t:]) for t in range(steps)]))
                expected.append(torch.stack(paths))
            torch.testing.assert_close(result.returns, torch.stack(expected).permute(2, 0, 1))
            self.assertEqual(result.sampled_queries, k * int(weights.count_nonzero()))
            self.assertEqual(len(requested), result.forecasts)
            self.assertEqual(set(forecasted), requested)
            self.assertEqual(len(forecasted), len(requested))
            uncached = sampled_risk(
                logits, cost, rows, weights, budget=b, paths=k, tape=draws, deduplicate=False
            )
            self.assertEqual(uncached.forecasts, uncached.sampled_queries)
            torch.testing.assert_close(uncached.returns, result.returns)
            torch.testing.assert_close(
                torch.autograd.grad(uncached.loss.mean(), params),
                torch.autograd.grad(result.loss.mean(), params),
            )
            final = greedy_memory(logits, rows, budget=b, steps=steps)
            torch.testing.assert_close(final, torch.arange(steps, steps + b).expand(len(rows), -1))

    def test_terminal_credit_to_every_earlier_decision(self):
        steps = 11
        params = torch.zeros(steps, 2, dtype=torch.float64, requires_grad=True)
        frame_error = torch.tensor(2.0, requires_grad=True)
        draws = torch.tensor([[[0.25, 0.75]]]).expand(steps, 1, 2)

        def terminal(ids, times, kept):
            self.assertTrue((times == steps - 1).all())
            return (kept[:, 0] == steps) * frame_error

        result = sampled_risk(
            lambda i, t, p: params[t],
            terminal,
            torch.tensor([7]),
            torch.arange(steps) == steps - 1,
            budget=1,
            paths=2,
            tape=draws,
        )
        torch.testing.assert_close(result.returns, torch.tensor([2.0, 0.0]).expand(steps, 1, 2))
        self.assertEqual(result.forecasts, 2)
        result.loss.sum().backward()
        self.assertIsNone(frame_error.grad)
        torch.testing.assert_close(params.grad, params.new_tensor([1.0, -1.0]).expand(steps, 2))

    def test_no_credit_for_decisions_after_query(self):
        steps = 5
        params = torch.zeros(steps, 2, requires_grad=True)
        tape = torch.tensor([[[0.25, 0.75]]]).expand(steps, 1, 2)
        result = sampled_risk(
            lambda i, t, p: params[t],
            lambda i, t, m: m[:, 0].float(),
            torch.tensor([0]),
            torch.arange(steps) == 2,
            budget=1,
            paths=2,
            tape=tape,
        )
        result.loss.sum().backward()
        torch.testing.assert_close(params.grad[:3], torch.tensor([[1.5, -1.5]]).expand(3, -1))
        torch.testing.assert_close(params.grad[3:], torch.zeros_like(params.grad[3:]))

    def test_generator_and_invalid_inputs(self):
        rows, weights = torch.tensor([0]), torch.ones(4)

        def run(**kw):
            return sampled_risk(
                lambda i, t, p: p.float(), lambda i, t, m: m[:, 0].float(), rows, weights, **kw
            )

        state = torch.random.get_rng_state()
        a, b = (run(budget=4, generator=torch.Generator().manual_seed(42)) for _ in range(2))
        torch.testing.assert_close(a.log_prob, b.log_prob)
        torch.testing.assert_close(a.returns, b.returns)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        for kw in (
            dict(budget=0),
            dict(budget=1, paths=1),
            dict(budget=3, tape=torch.ones(4, 1, 4)),
            dict(budget=1, tape=torch.zeros(2, 2, 2)),
        ):
            with self.assertRaises(ValueError):
                run(**kw)


if __name__ == "__main__":
    unittest.main()
