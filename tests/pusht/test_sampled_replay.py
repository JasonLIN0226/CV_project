"""Synthetic checks and saved-tensor accounting for chunked policy replay."""
import sys
import unittest

import torch
from torch import nn

from bounded_memory.methods.sampled_replay import sampled_replay_backward
from bounded_memory.methods.sampled_risk import sampled_risk


class Policy(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width),
                                   nn.Tanh(), nn.Linear(width, 1))

    def forward(self, rows, times, pool):
        x = torch.stack((pool, (times[:,None]-pool), rows[:,None].expand_as(pool)), 2)
        return self.score(x.to(self.score[0].weight)/12).squeeze(-1)


class Cost(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.125), requires_grad=False)
        self.calls = []

    def forward(self, rows, times, kept):
        if torch.is_grad_enabled():
            raise AssertionError("Unexpected world-model gradient")
        self.calls.append(list(zip(rows.tolist(), times.tolist(), map(tuple, kept.tolist()))))
        return (kept.to(self.scale).mean(1) + times + rows) * self.scale


class TimePolicy(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.scores = nn.Parameter(torch.zeros(steps, 2, dtype=torch.float64))

    def forward(self, rows, times, pool):
        return self.scores[times]


class SavedElements:
    """Count references saved by autograd, including aliases and repeated parameter saves."""
    class Save:
        def __init__(self, owner, tensor):
            self.owner = owner
            self.tensor = tensor.detach()
            owner.live += self.tensor.numel()
            owner.peak = max(owner.peak, owner.live)

        def __del__(self):
            self.owner.live -= self.tensor.numel()

    def __init__(self):
        self.live = self.peak = 0

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(lambda x:self.Save(self, x), lambda saved:saved.tensor)


def memory_probe(steps, chunk_size):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7401)
        model, cost = Policy(64).eval(), Cost().eval()
        rows = torch.tensor([2, 4, 7])
        weights = torch.full((steps,), .5/(steps-1))
        weights[-1] = .5
        draws = torch.rand(steps, len(rows), 8)
        options = dict(budget=4, paths=8, tape=draws)
        counter = SavedElements()
        with counter.hooks():
            if chunk_size is None:
                result = sampled_risk(model, cost, rows, weights, **options)
                result.loss.mean().backward()
            else:
                result = sampled_replay_backward(model, cost, rows, weights, chunk_size=chunk_size, **options)
        if counter.live:
            raise AssertionError("Unreleased autograd saves")
        return counter.peak


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(655)

    def test_direct_pusht_callbacks_on_synthetic_examples(self):
        from scripts.train_scorer import acquisition_pusht as A
        from scripts.train_scorer.acquisition_pusht_test import artificial

        raw, basis = artificial()
        d = {k:raw[k] for k in ("p", "q", "actions")}
        target = torch.randn(4, 9, 2, basis["mean"].numel())
        y = target @ basis["basis"]
        norm = target.square().sum(-1)

        class Actor(A.F.R.Scorer):
            def forward(self, rows, times, pool):
                return super().forward(A.features(d, rows, times+A.F.FIRST, pool))

        class World(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = A.Reader()
                self.adapter = A.Reader(True)
                torch.nn.init.normal_(self.adapter.head[-1].weight, std=.15)

            def forward(self, rows, times, kept):
                t = times+A.F.FIRST
                ctx = A.context(d, rows, t)
                valid = torch.ones_like(kept, dtype=torch.bool)
                memory = A.slots(d, rows, t, kept, valid)
                pred = self.base(ctx)+self.adapter(ctx, memory, valid)
                return A.mse(pred, y[rows,t], norm[rows,t], basis).mean(-1)

        actor, world = Actor(hidden=16).eval(), World().eval().requires_grad_(False)
        rows = torch.tensor([1,2,1])
        options = dict(budget=2, paths=16, tape=torch.rand(3,3,16))
        for weights in (torch.tensor([.25,.25,.5]), torch.tensor([0.,0.,1.])):
            actor.zero_grad(set_to_none=True)
            full = sampled_risk(actor, world, rows, weights, **options)
            ref = torch.autograd.grad(full.loss.mean(), tuple(actor.parameters()))
            replay = sampled_replay_backward(actor, world, rows, weights, chunk_size=2, **options)
            torch.testing.assert_close(replay.returns, full.returns, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(replay.log_prob, full.log_prob, atol=0, rtol=0)
            torch.testing.assert_close(tuple(p.grad for p in actor.parameters()), ref, atol=1e-6, rtol=1e-5)
            self.assertEqual(replay.forecasts, full.forecasts)

    def test_uneven_chunks_and_arbitrary_slots(self):
        rows = torch.tensor([3, 2, 3])
        for b,k,c in ((1, 2, 1), (2, 16, 4), (5, 3, 4), (17, 5, 6), (72, 4, 20)):
            for dedup in (True, False):
                with self.subTest(budget=b, paths=k, chunk=c, deduplicate=dedup):
                    policy, world = Policy().double().eval(), Cost().double().eval()
                    weights = torch.rand(11, 3, dtype=torch.float64)
                    weights[::2, 0] = 0.
                    weights[1:6, 1] = 0.
                    tape = torch.rand(11, len(rows), k)
                    kwargs = dict(budget=b, paths=k, tape=tape, deduplicate=dedup)
                    original = sampled_risk(policy, world, rows, weights, **kwargs)
                    expected = torch.autograd.grad(original.loss.mean(), tuple(policy.parameters()))
                    original_calls = world.calls.pop()
                    before = [p.detach().clone() for p in policy.parameters()]
                    for p in policy.parameters():
                        p.grad = torch.full_like(p, .25)
                    result = sampled_replay_backward(policy, world, rows, weights, chunk_size=c, **kwargs)
                    self.assertEqual(result.sampled_queries, original.sampled_queries)
                    self.assertEqual(result.forecasts, original.forecasts)
                    self.assertEqual(result.forecast_batches, len(world.calls))
                    self.assertEqual(result.chunks, (11+c-1)//c)
                    self.assertEqual(sorted(original_calls), sorted(x for calls in world.calls for x in calls))
                    for name in ("returns", "log_prob", "loss"):
                        actual = getattr(result, name)
                        self.assertFalse(actual.requires_grad)
                        torch.testing.assert_close(actual, getattr(original, name), rtol=0, atol=0)
                    self.assertGreater(sum(float(g.abs().sum()) for g in expected), 1.e-8)
                    for p,g,x in zip(policy.parameters(), expected, before):
                        torch.testing.assert_close(p.grad, g+.25, rtol=1.e-11, atol=1.e-12)
                        torch.testing.assert_close(p, x)
                    self.assertIsNone(world.scale.grad)

    def test_terminal_credit_crosses_every_zero_weight_chunk(self):
        class Terminal(Cost):
            def forward(self, ids, t, memory):
                super().forward(ids, t, memory)
                return (memory[:,0] == 11).double() * 2

        policy, world = TimePolicy(11).eval(), Terminal().eval()
        rows = torch.tensor([3])
        weights = torch.arange(11) == 10
        options = dict(budget=1, paths=2, tape=torch.tensor([[[.25,.75]]]).expand(11,1,2))
        standard = sampled_risk(policy, world, rows, weights, **options)
        baseline, = torch.autograd.grad(standard.loss.mean(), policy.scores)
        world.calls.clear()
        result = sampled_replay_backward(policy, world, rows, weights, chunk_size=3, **options)
        self.assertEqual(result.chunks, 4)
        self.assertEqual(result.forecast_batches, 1)
        self.assertEqual(world.calls, [[(3,10,(0,)), (3,10,(11,))]])
        torch.testing.assert_close(policy.scores.grad, baseline, rtol=0, atol=0)
        torch.testing.assert_close(baseline, policy.scores.new_tensor([1.,-1.]).expand(11,2))
        torch.testing.assert_close(result.returns, policy.scores.new_tensor([2.,0.]).expand(11,1,2))

    def test_intermediate_only_and_generated_tape(self):
        policy, world = TimePolicy(13).eval(), Cost().double().eval()
        rows = torch.tensor([4, 8])
        weights = (torch.arange(13) == 5).double()
        rng_state = torch.random.get_rng_state()
        options = dict(paths=7, budget=1)
        standard = sampled_risk(policy, world, rows, weights,
                                generator=torch.Generator().manual_seed(91), **options)
        baseline, = torch.autograd.grad(standard.loss.mean(), policy.scores)
        result = sampled_replay_backward(policy, world, rows, weights, chunk_size=4,
                                         generator=torch.Generator().manual_seed(91), **options)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_state)
        torch.testing.assert_close(result.returns, standard.returns)
        torch.testing.assert_close(policy.scores.grad, baseline)
        self.assertFalse(policy.scores.grad[6:].any())
        self.assertEqual(result.forecast_batches, 1)

    def test_invalid_inputs_and_unfrozen_models(self):
        policy, world = Policy().eval(), Cost().eval()
        rows = torch.tensor([2])
        weights = torch.ones(5)
        args = dict(paths=2, budget=2, chunk_size=2)
        for opts in (dict(paths=1), dict(chunk_size=0), dict(budget=0),
                     dict(tape=torch.ones(5,1,2)), dict(tape=torch.zeros(6,1,2))):
            with self.assertRaises(ValueError):
                sampled_replay_backward(policy, world, rows, weights, **{**args, **opts})
        for invalid in (torch.zeros(5), -weights, weights.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                sampled_replay_backward(policy, world, rows, invalid, **args)
        with self.assertRaises(ValueError):
            sampled_replay_backward(policy.train(), world, rows, weights, **args)
        with self.assertRaises(ValueError):
            sampled_replay_backward(policy.eval(), world.requires_grad_(True), rows, weights, **args)
        with self.assertRaises(TypeError):
            sampled_replay_backward(policy, world.forward, rows, weights, **args)
        with self.assertRaises(RuntimeError), torch.no_grad():
            sampled_replay_backward(policy, world.requires_grad_(False), rows, weights, **args)

    def test_dropout_hidden_state_and_mutated_scores_fail_before_commit(self):
        class Drop(TimePolicy):
            def forward(self, *args):
                return nn.functional.dropout(super().forward(*args), training=True)

        class Mutated(Cost):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.zeros(()))

            def forward(self, *args):
                self.counter.add_(1)
                return super().forward(*args)

        class Changed(TimePolicy):
            def forward(self, rows, t, pool):
                scores = super().forward(rows, t, pool)
                if torch.is_grad_enabled() and t[0] >= 4:
                    return scores + scores.new_tensor([1.,-1.])
                return scores

        for model, world in ((Drop(7), Cost()), (TimePolicy(7), Mutated()), (Changed(7), Cost())):
            model.scores.grad = torch.ones_like(model.scores)
            with self.assertRaises(RuntimeError):
                sampled_replay_backward(model.eval(), world.eval(), torch.tensor([0]), torch.ones(7),
                                        budget=1, chunk_size=2, paths=2)
            torch.testing.assert_close(model.scores.grad, torch.ones_like(model.scores))

    def test_saved_tensors_are_bounded_by_chunk_not_horizon(self):
        full_short, full_long = [memory_probe(n, None) for n in (16,64)]
        short, long = [memory_probe(n, 4) for n in (16,64)]
        self.assertEqual(short, long)
        self.assertGreater(full_long, 3 * full_short)
        self.assertGreater(full_long, 8 * long)
        self.assertLess(long, memory_probe(64, 8))


if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]:
        torch.set_num_threads(1)
        print("steps original replay4 replay16")
        for steps in (16, 64, 128):
            print(steps, *(memory_probe(steps, chunk) for chunk in (None,4,16)))
    else:
        unittest.main()
