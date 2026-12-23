"""Synthetic CPU checks for the shared tuning protocol. No dataset or checkpoint access."""
from types import SimpleNamespace
import unittest

import torch

from bounded_memory.methods.sampled_risk import greedy_memory, sampled_risk
from scripts.train_scorer.unified_retention import Actor as Original
from scripts.train_scorer.unified_tuned import Actor, CONFIGS, dev_split


class TuningChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        self.dim = 19
        self.features = torch.randn(6, 3, self.dim)
        self.clock = torch.tensor([0, 2, 3, 5, 11, 42])
        self.pool = torch.stack((self.clock//2, self.clock+1, self.clock+2), dim=1)

    def test_default_matches_frozen_implementation(self):
        defaults = [c for c in CONFIGS if not c['interaction'] and not c['exploration']]
        self.assertTrue(defaults)
        for config in defaults:
            with self.subTest(config=config['name']):
                torch.manual_seed(113)
                original = Original(self.dim)
                torch.manual_seed(113)
                tuned = Actor(self.dim, config)
                self.assertEqual(tuned.epsilon, 0.)
                args = (self.features, self.clock, self.pool)
                a, b = original(*args), tuned(*args)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                probe = torch.randn_like(a)
                da = torch.autograd.grad((a*probe).sum(), tuple(original.parameters()))
                db = torch.autograd.grad((b*probe).sum(), tuple(tuned.parameters()))
                torch.testing.assert_close(da, db)

    def test_grid_and_capacity(self):
        self.assertEqual(len(CONFIGS), 8)
        self.assertEqual(len({c['name'] for c in CONFIGS}), 8)
        self.assertEqual({c['exploration'] for c in CONFIGS}, {0., .06})
        self.assertEqual({c['interaction'] for c in CONFIGS}, {False, True})
        for dim in (self.dim, 517):
            count = sum(p.numel() for p in Original(dim).parameters())
            for config in CONFIGS:
                with self.subTest(config=config['name'], dim=dim):
                    model = Actor(dim, config)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                    self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)

    def test_exploration_and_sampled_gradients(self):
        observations = torch.randn(6, 8, self.dim)
        rows = torch.arange(6)
        weights = torch.tensor([.1, .1, .1, .1, .1, .5])
        tape = torch.rand(6, len(rows), 16)
        for config in CONFIGS:
            with self.subTest(config=config['name']):
                model = Actor(self.dim, config).train()
                self.assertEqual(model.epsilon, 0.)
                eps = config['exploration']
                for scale in (1., 300.):
                    inputs = (self.features*scale, self.clock, self.pool)
                    model.epsilon = 0.
                    base = model(*inputs).softmax(-1)
                    model.epsilon = eps
                    probs = model(*inputs).softmax(-1)
                    self.assertEqual(probs.shape, self.pool.shape)
                    self.assertTrue(torch.isfinite(probs).all())
                    self.assertGreaterEqual(float(probs.detach().min()), eps/3-1e-6)
                    torch.testing.assert_close(probs, (1-eps)*base+eps/3, atol=1e-6, rtol=1e-5)

                def logits(ids, clock, pool):
                    return model(observations[ids[:, None], pool], clock, pool)

                def cost(ids, clock, kept):
                    return ((kept[:, 0]+2*kept[:, 1]).float()-ids).square()/100

                result = sampled_risk(logits, cost, rows, weights, budget=2, paths=16, tape=tape)
                result.loss.mean().backward()
                gradients = [p.grad for p in model.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0.)

    def test_greedy_ties_delete_oldest(self):
        rows = torch.arange(3)
        for config in CONFIGS:
            with self.subTest(config=config['name']):
                model = Actor(self.dim, config).eval()
                with torch.no_grad():
                    for p in model.parameters():
                        p.zero_()

                def logits(ids, clock, pool):
                    return model(self.features[ids], clock, pool)

                kept = greedy_memory(logits, rows, budget=2, steps=7)
                torch.testing.assert_close(kept, torch.tensor([[7, 8]]).expand(len(rows), -1))

    def test_dev_split_is_group_disjoint(self):
        for keys in (-torch.arange(1, 49), torch.arange(-24, 24)*17+3):
            train_groups = keys.repeat_interleave(1+torch.arange(len(keys))%4)
            train_groups = train_groups[torch.randperm(len(train_groups))]
            groups = torch.cat((train_groups, torch.tensor([9001, 9001, 9023, 9023])))
            data = SimpleNamespace(groups=groups, train_ids=torch.arange(len(train_groups)),
                                   eval_ids=torch.arange(len(train_groups), len(groups)))
            fit, dev = dev_split(data)
            for part in (fit, dev):
                self.assertEqual(part.dtype, torch.long)
                self.assertEqual(part.ndim, 1)
                self.assertGreater(len(part), 0)
                self.assertFalse(torch.isin(part, data.eval_ids).any())
            torch.testing.assert_close(torch.cat((fit, dev)).sort().values, data.train_ids)
            self.assertFalse(torch.isin(groups[fit], groups[dev]).any())
            self.assertEqual(len(groups[dev].unique()), len(keys)//4)
            data.train_ids = data.train_ids.flip(0)
            fit2, dev2 = dev_split(data)
            torch.testing.assert_close(fit.sort().values, fit2.sort().values)
            torch.testing.assert_close(dev.sort().values, dev2.sort().values)
            groups[data.eval_ids[0]] = groups[fit[0]]
            with self.assertRaises((ValueError, AssertionError)):
                dev_split(data)


if __name__ == '__main__':
    unittest.main(verbosity=2)
