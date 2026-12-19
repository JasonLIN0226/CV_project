"""Small dense oracles for the sparse visited-memory PushT estimator."""
import unittest
from unittest.mock import patch

import torch

from scripts.train_scorer import acquisition_sampled as sampled
from scripts.train_scorer import acquisition_sparse as sparse
from scripts.train_scorer.acquisition_pusht_test import artificial


A, X, F = sparse.A, sampled.X, sparse.F


def fixture(dtype=torch.float32):
    source, b = artificial()
    d = {k:source[k] for k in sparse.INPUTS}
    d["q"][0] = F.FIRST
    d["p"] = d["p"].to(dtype)
    d["actions"] = d["actions"].to(dtype)
    b = {k:v.to(dtype) for k, v in b.items()}
    target = torch.randn(len(d["q"]), 9, 2, b["mean"].numel(), dtype=dtype)
    y = dict(y=target @ b["basis"], squared=target.square().sum(-1))
    base, adapter = A.Reader().to(dtype), A.Reader(True).to(dtype)
    torch.nn.init.normal_(adapter.head[-1].weight, std=.2)
    model = F.R.Scorer(hidden=16).to(dtype)
    return model, d, y, b, base, adapter


@torch.no_grad()
def dense(d, y, b, base, adapter):
    q = d["q"]
    table = {}
    for t in range(F.FIRST, int(q.max()) + 1):
        eligible = torch.where(q >= t)[0]
        i, j = F.pairs(t - A.R + 1, q.device)
        r = eligible.repeat_interleave(len(i))
        times = torch.full_like(r, t)
        pairs = torch.stack([i, j], 1).repeat(len(eligible), 1)
        valid = torch.ones_like(pairs, dtype=torch.bool)
        ctx = A.context(d, r, times)
        coeff = base(ctx) + adapter(ctx, A.slots(d, r, times, pairs, valid), valid)
        costs = A.mse(coeff, y["y"][r, t], y["squared"][r, t], b)
        table[t] = costs.new_zeros(len(q), len(i), 2)
        table[t][eligible] = costs.reshape(len(eligible), len(i), 2)
    return table


class SparseTest(unittest.TestCase):
    def test_tape_replay_and_gradients_against_dense(self):
        model, d, y, b, base, adapter = fixture()
        costs = {t:v.mean(-1) for t, v in dense(d, y, b, base, adapter).items()}
        rows = torch.tensor([0, 3, 2, 0, 1])
        tape = torch.rand(3, len(rows), 16)
        obj, risk, logs = sampled.surrogate(model, d, costs, rows, tape)
        expected = torch.autograd.grad(obj.mean(), tuple(model.parameters()))
        active = torch.arange(6, 9)[:, None] <= d["q"][rows]
        for compressed in (False, True):
            batch = sparse.SparseBatch(d, y, b, base, adapter, deduplicate=compressed, chunk=7)
            output, observed, trace = batch.estimate(model, rows, tape)
            actual = torch.autograd.grad(output.mean(), tuple(model.parameters()))
            torch.testing.assert_close(observed, risk, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(trace[active], logs[active])
            self.assertFalse(trace[~active].any())
            torch.testing.assert_close(output, obj, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
            self.assertFalse(observed.requires_grad)
            self.assertFalse(trace.requires_grad)
            self.assertEqual(batch.counts["active_decisions"], int(active.sum()) * tape.size(2))
            self.assertEqual(batch.counts["sampled_queries"], batch.counts["active_decisions"])
            if compressed:
                self.assertLess(batch.counts["reader_calls"], batch.counts["sampled_queries"])
            else:
                self.assertEqual(batch.counts["reader_calls"], batch.counts["sampled_queries"])
            batch.reset_counts()
            self.assertFalse(any(batch.counts.values()))
            loss = batch.loss(model, rows, tape)
            torch.testing.assert_close(loss, risk.mean(1), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(torch.autograd.grad(loss.mean(), tuple(model.parameters())),
                                       expected, rtol=1e-4, atol=1e-6)

    def test_integrated_pair_of_rollouts_matches_exact_dp(self):
        model, d, y, b, base, adapter = fixture(torch.float64)
        costs = {t:v.mean(-1) for t, v in dense(d, y, b, base, adapter).items()}
        actions = torch.cartesian_prod(*[torch.arange(3)]*6).reshape(-1, 2, 3).permute(2, 0, 1)
        rows = torch.ones(actions.size(1), dtype=torch.long)
        for mixed in (True, False):
            batch = sparse.SparseBatch(d, y, b, base, adapter, mixed=mixed)
            obj, returns, logs = batch.estimate(model, rows, torch.zeros_like(actions), forced=actions)
            p = logs.sum((0, 2)).exp()
            value = X.risk(model, d, costs, rows[:1], mixed)[0]
            torch.testing.assert_close(p.sum(), torch.ones_like(value), atol=1e-12, rtol=0)
            torch.testing.assert_close(p @ returns.mean(1), value, atol=1e-12, rtol=0)
            exact = torch.autograd.grad(value, tuple(model.parameters()))
            estimated = torch.autograd.grad(p @ obj, tuple(model.parameters()))
            torch.testing.assert_close(estimated, exact, atol=1e-12, rtol=0)
            self.assertGreater(sum(float(g.abs().sum()) for g in exact), 1e-6)
            self.assertEqual(batch.counts["base_calls"], 3 if mixed else 1)
            self.assertEqual(batch.counts["reader_calls"], 3+6+10 if mixed else 10)
            self.assertEqual(batch.counts["sampled_queries"], len(rows)*2*(3 if mixed else 1))

    def test_only_visited_states_and_actual_forward_counts(self):
        model, d, y, b, base, adapter = fixture()
        rows = torch.tensor([3, 0, 1, 0])
        tape = torch.zeros(3, 4, 5)
        measured = {m:[] for m in (model, base, adapter)}
        hooks = [m.register_forward_hook(lambda m, inputs, result: measured[m].append(len(inputs[0])))
                 for m in measured]
        no = AssertionError("Dense training operation")
        try:
            with patch.object(A.DP, "geometry", side_effect=no), patch.object(F, "pairs", side_effect=no), \
                    patch.object(F, "pair_id", side_effect=no), patch.object(X, "tables", side_effect=no), \
                    patch.object(A, "terminal_table", side_effect=no):
                for dedup in (True, False):
                    for calls in measured.values():
                        calls.clear()
                    batch = sparse.SparseBatch(d, y, b, base, adapter, deduplicate=dedup, chunk=4)
                    batch.loss(model, rows, tape).mean().backward()
                    expected = 6 if dedup else 35
                    self.assertEqual(batch.counts["reader_calls"], expected)
                    self.assertEqual(batch.counts["paths"], 20)
                    self.assertEqual(batch.counts["active_decisions"], 35)
                    self.assertEqual(sum(measured[model]), 35)
                    self.assertEqual(sum(measured[base]), 6)
                    self.assertEqual(sum(measured[adapter]), expected)
                    for name, m in (("selector", model), ("base", base), ("adapter", adapter)):
                        self.assertEqual(batch.counts[name+"_batches"], len(measured[m]))
                    self.assertTrue(all(p.grad is None for m in (base, adapter) for p in m.parameters()))
        finally:
            for h in hooks:
                h.remove()

    def test_greedy_costs_and_memory(self):
        model, d, y, b, base, adapter = fixture()
        price = dense(d, y, b, base, adapter)
        rows = torch.tensor([2, 0, 3, 1])
        batch = sparse.SparseBatch(d, y, b, base, adapter, mixed=False)
        losses, memory, counts = batch.greedy(model, rows)
        pools, terminal = X.W.rollout(d, rows, model)
        self.assertEqual(tuple(memory.shape), (4, 3, 2))
        self.assertEqual(tuple(losses.shape), (4, 3, 2))
        self.assertEqual(counts["updates"], 0)
        self.assertEqual(counts["reader_calls"], 9)
        self.assertEqual(counts["active_decisions"], 9)
        self.assertFalse(losses.requires_grad)
        for k, (t, cost) in enumerate(price.items()):
            valid = d["q"][rows] >= t
            pair = pools[:, k+1, :2] if k+1 < batch.steps else terminal
            CHECK = torch.testing.assert_close
            CHECK(memory[valid, k], pair[valid])
            CHECK(memory[~valid, k], torch.full_like(memory[~valid, k], -1))
            self.assertFalse(losses[~valid, k].any())
            CHECK(losses[valid, k], cost[rows[valid], F.pair_id(*pair[valid].T)])

    def test_no_future_or_target_leakage(self):
        model, d, y, b, base, adapter = fixture()
        rows = torch.arange(4)
        tape = torch.rand(3, 4, 8)
        batch = sparse.SparseBatch(d, y, b, base, adapter)
        _, risk, before = batch.estimate(model, rows, tape)
        y["squared"] += 1.e4
        _, changed, after = batch.estimate(model, rows, tape)
        torch.testing.assert_close(before, after, atol=0, rtol=0)
        self.assertTrue((changed > risk).all())
        d["p"][:, 7:] += 100.
        d["actions"][:, 6:] += 100.
        later = batch.estimate(model, rows, tape)[2]
        torch.testing.assert_close(before[0], later[0], atol=0, rtol=0)
        self.assertFalse(torch.equal(before[1:], later[1:]))
        with self.assertRaises(ValueError):
            sparse.SparseBatch(dict(**d, cue=rows), y, b, base, adapter)
        with self.assertRaises(ValueError):
            sparse.SparseBatch(d, dict(**y, cue=rows), b, base, adapter)
        with self.assertRaises(ValueError):
            batch.estimate(model, rows, tape[:, :, :1])

    def test_credit_runs_only_backwards(self):
        logp = torch.zeros(3, 1, 2, requires_grad=True)
        for step in range(3):
            costs = torch.zeros_like(logp)
            costs[step, 0, 0] = 1.
            obj, _, _ = sparse.reinforce(logp, costs)
            actual = torch.autograd.grad(obj, logp)[0]
            expected = torch.zeros_like(logp)
            expected[:step+1] = torch.tensor([.5, -.5])
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
