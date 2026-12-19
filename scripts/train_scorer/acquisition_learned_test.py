"""Synthetic tests of the frozen A6 baseline comparison, independent of all experiment outputs."""
import unittest

import numpy as np
import torch

from scripts.aggregate_results import acquisition_learned as report
from scripts.train_scorer import acquisition_learned_pafu as P
from scripts.train_scorer import acquisition_learned_targets as T

A, F = T.A, T.F


class Baselines(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(113)
        self.d = dict(q=torch.tensor([6, 8, 11]), p=torch.randn(3, 12, 128), actions=torch.randn(3, 23, 2))

    def test_prefix_forecast_labels(self):
        base, adapter = A.Reader(), A.Reader(True)
        torch.nn.init.normal_(adapter.head[-1].weight, std=0.07)
        basis = torch.linalg.qr(torch.randn(200, 128)).Q
        b = dict(gram=basis.T @ basis, basis=basis, mean=torch.zeros(200), offset=torch.randn(2, 200))
        table, stats = T.imitate(self.d, b, base, adapter)
        self.assertEqual(stats["full_reference_calls"], 10)
        self.assertLess(stats["worst_decoded"], 5e-5)
        self.assertGreater(float(table[8].max()), 1e-7)
        self.assertEqual(float(table[8][0].abs().max()), 0.)
        altered = {k: v.clone() for k, v in self.d.items()}
        altered["p"][:, 9:] += 100
        altered["actions"][:, 20:] += 100
        other, _ = T.imitate(altered, b, base, adapter)
        for t in range(F.FIRST, 9):
            torch.testing.assert_close(table[t], other[t], rtol=0., atol=0.)

    def test_attention_replay(self):
        episodes = P.views(self.d)
        changed = P.views(self.d)
        changed[-1].p[9:] += 1000
        for key, module in P.ARMS.items():
            if key == "pafu_write":
                model = module.SalienceHead(3*A.RANK)
                expected = module.select(model, episodes, "cpu")
            else:
                model = module.SalienceStudent(5*A.RANK+1)
                expected = module.select(model, episodes)
            traces = [P.replay(key, model, e) for e in episodes]
            self.assertEqual([trace[-1] for trace in traces], expected)
            self.assertEqual(traces[-1][:3], P.replay(key, model, changed[-1])[:3])
            for trace in traces:
                old = [0, 1]
                for t, kept in enumerate(trace, F.FIRST):
                    self.assertTrue(len(set(kept)) == 2 and set(kept) <= set(old+[t-A.R]))
                    old = kept
            for param in model.parameters():
                param.detach().zero_()
            self.assertEqual(P.replay(key, model, episodes[-1])[-1], [6, 7])

    def test_grouped_comparisons(self):
        ids = np.arange(96).reshape(32, 3)
        draws = np.random.default_rng(3).integers(0, 32, (100, 32))
        packs = []
        for effect in (0.1, 0., -0.04):
            rows = {}
            for name, value in ((report.COLD, effect), ("cold_mixed_imitate", 0.)):
                rows[name] = {m: np.arange(96)+value for m in report.METRICS+("stochastic",)}
            packs.append((rows, {k: dict(seconds=1., updates=1350) for k in rows}, {}))
        paired = report.compare(packs, ids, draws)["contrasts"]["mixed"][report.COLD]["cold_mixed_imitate"]
        np.testing.assert_allclose([paired[k] for k in ("lo", "hi", "diff")], 0.02)
        np.testing.assert_allclose(paired["seed_diff"], [0.1, 0., -0.04])


if __name__ == "__main__":
    unittest.main()
