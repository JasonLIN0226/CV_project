"""Streaming budgets and train/deploy boundaries on synthetic features."""

import unittest

import torch

from retention.baselines import framemorrow as fm
from retention.baselines import pacc, pafu, space, stream


class BaselineTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(37)

    def test_no_recovery_or_hidden_input_views(self):
        frames = torch.randn(10, 3, requires_grad=True)
        streams = (
            (stream.fifo(2), lambda i: {}),
            (stream.reservoir(2, seed=6), lambda i: {}),
            (stream.diversity(2), lambda i: dict(anchor=frames[i])),
            (stream.temporal_buckets(2, recent_width=2), lambda i: dict(clock=i + 2)),
        )
        for policy, context in streams:
            old = ()
            for i, value in enumerate(frames):
                kept = policy.write(i, value, **context(i))
                self.assertEqual(len(kept), min(i + 1, 2))
                self.assertEqual(tuple(sorted(kept)), kept)
                self.assertTrue(set(kept) <= set(old + (i,)))
                for r in policy.records:
                    self.assertFalse(r.value.requires_grad)
                    self.assertNotEqual(r.value.data_ptr(), frames[r.time].data_ptr())
                    torch.testing.assert_close(r.value, frames[r.time])
                old = kept

    def test_weaver_tracks_frame_time_and_warmup(self):
        self.assertEqual(stream.weaver_sparse(range(5)), [0])
        self.assertEqual(stream.weaver_sparse(range(12)), [5, 10])
        self.assertEqual(stream.weaver_sparse((1, 5, 7, 13), stride=3, phase=1), [7, 13])
        self.assertEqual(stream.weaver_sparse((1, 2, 3)), [])
        for times in ([-1], [1, 1], [3, 2]):
            with self.assertRaises(ValueError):
                stream.weaver_sparse(times)

    def test_reservoir_uses_arrival_count(self):
        a, b = (stream.reservoir(4, seed=93) for _ in range(2))
        for t in range(50):
            self.assertEqual(tuple(3 * i for i in a.write(t)), b.write(3 * t))

    def test_write_once_vs_rescore(self):
        calls = []

        def score(frame):
            calls.append(frame.item())
            return frame.item()

        policy = stream.write_once(2, score)
        for i, val in enumerate([1.0, 5.0, 5.0, 5.0]):
            policy.write(i, torch.tensor([val]))
        self.assertEqual(calls, [1.0, 5.0, 5.0, 5.0])
        self.assertEqual(policy.indices, (2, 3))
        scorer = stream.rescore(2, lambda pool, *, weights: weights)
        scorer.write(0)
        scorer.write(1)
        self.assertEqual(scorer.write(2, weights=[3.0, 1.0, 2.0]), (0, 2))
        self.assertEqual(scorer.write(3, weights=[0.0, 1.0, 2.0]), (2, 3))

    def test_attention_group_peaks_and_causal_fit(self):
        a = torch.tensor([[0.8, 0.2], [0.6, 0.4], [0.4, 0.6], [0.1, 0.9]], requires_grad=True)
        y = pafu.teacher_salience(a)
        self.assertFalse(y.requires_grad)
        torch.testing.assert_close(y, torch.tensor([0.7, 0.5]))
        x = torch.randn(2, 9)
        before = torch.random.get_rng_state()
        model = pafu.fit(x, y, seed=5, steps=2, batch=2, hidden=8)
        torch.testing.assert_close(before, torch.random.get_rng_state())
        policy = pafu.online(model, 2)
        frames = torch.randn(8, 3)
        scores = []
        for j in range(6):
            recent = frames[j + 1 : j + 3]
            scores.append(float(model(pafu.write_features(frames[j], recent)[None]).detach()[0]))
            policy.write(j, frames[j], recent=recent)
        top = sorted(range(6), key=lambda k: (scores[k], k))[-2:]
        self.assertEqual(policy.indices, tuple(sorted(top)))

    def test_compressor_padding_and_bounded_recurrence(self):
        module = pacc.Compressor(5, width=8, layers=1, heads=2, slots=3, action_dim=4)
        x, u, t = torch.randn(2, 6, 5), torch.randn(2, 6, 4), torch.arange(6).expand(2, 6)
        valid = t < 4
        z = module.compress(x, u, t, valid)
        x[:, 4:] = float("nan")
        torch.testing.assert_close(z, module.compress(x, u, t, valid))
        memory = None
        for i in range(4):
            memory = module.fold(memory, x[:, i], u[:, i])
            self.assertEqual(memory.shape, (2, 3, 8))
        feature, action, age = module.items(memory)
        self.assertEqual(feature.shape, (2, 3, 5))
        self.assertEqual(action.shape, (2, 3, 4))
        self.assertTrue((age > 0).all())
        (feature.square().mean() + z.square().mean()).backward()
        self.assertTrue(torch.isfinite(module.queries.grad).all())

    def test_frame_selector_keeps_future_out_of_deployment(self):
        model = fm.FrameMorrow(
            fm.SelectorConfig(
                visual_dim=4,
                condition_dim=3,
                hidden_dim=8,
                layers=1,
                heads=2,
                ffn_dim=16,
                queries=2,
                max_positions=12,
            )
        )
        x, recent, context = torch.randn(5, 4), torch.randn(2, 4), torch.randn(1, 3)
        forecast = torch.randn(1, 2, 4, requires_grad=True)
        targets = fm.teacher_scores(x[None], forecast)
        scores = model(x[None], recent[None], context[None])
        fm.ranking_loss(scores, targets)["loss"].backward()
        self.assertIsNone(forecast.grad)
        policy = fm.online(model, 2)
        for t, frame in enumerate(x):
            pool = (*policy.indices, t)
            kept = policy.write(t, frame, recent=recent, condition=context)
            if len(pool) > 2:
                with torch.no_grad():
                    logits = model(x[list(pool)][None], recent[None], context[None])[0]
                self.assertEqual(kept, tuple(j for i, j in enumerate(pool) if i != logits.argmin()))

    def test_reservoir_continuation_scores_every_initial_deletion(self):
        seen = []

        def cost(t, kept):
            self.assertFalse(torch.is_grad_enabled())
            seen.append(kept.clone())
            return kept.float().sum(-1)

        z = space.rollout_costs((0, 2, 5), (6, 8, 9), cost, seen=6, paths=16, seed=8)
        torch.testing.assert_close(z[0], torch.tensor([7.0, 5.0, 2.0]))
        self.assertEqual(z.shape, (4, 3))
        for old, cur, t in zip(seen, seen[1:], (6, 8, 9)):
            for a, b in zip(old, cur):
                self.assertEqual(len((b == t).any(-1).unique()), 1)
                for u, v in zip(a.tolist(), b.tolist()):
                    self.assertTrue(set(v) <= set(u + [t]))

    def test_retrieval_scores_candidates_then_drops_lowest_cost(self):
        x = torch.eye(6).reshape(2, 3, 6)
        bank = space.RetrievalBank(
            x, torch.tensor([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0]]), state_k=1, action_k=1
        )
        torch.testing.assert_close(bank.query(x[1]), torch.tensor([-1.0, 1.0, 0.0]))
        selector = space.online(bank, 2, lambda pool, *, features: features)
        selector.write(0)
        selector.write(1)
        self.assertEqual(selector.write(2, features=x[0]), (0, 1))
        self.assertEqual(selector.write(3, features=x[1]), (1, 3))
