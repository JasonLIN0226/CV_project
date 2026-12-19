import unittest

import numpy as np
import torch

from scripts.evaluate import acquisition_pusht_content as C
from scripts.train_scorer.acquisition_pusht_test import artificial


class ContentTests(unittest.TestCase):
    def test_permuted_donors(self):
        g = np.array([2, 1, 1, 2, 1, 2])
        ix, who = C.sibling_indices(g)
        self.assertEqual(ix.shape, (2, 3))
        for k in range(6):
            self.assertEqual(set(who[:, k].tolist()), set(np.flatnonzero(g == g[k]))-{k})

    def test_protected(self):
        for name in ("observations/cog_validation_000.npz", "evaluation_only/x.json", "cog_evaluation_000.npz",
                     "observation_index.json", "predictors/history.pt"):
            with self.assertRaises(PermissionError):
                C.guard("open", [name])

    def test_one_trajectory(self):
        torch.manual_seed(2)
        data, b = artificial()
        d = {k: v[:1].repeat(3, *([1]*(v.ndim-1))) for k, v in data.items()}
        d["p"][1, :4] += 3
        d["p"][2, :4] -= 3
        _, donors = C.sibling_indices(["X"]*3)
        base, adapter, empty = C.A.Reader(), C.A.Reader(True), C.A.Reader(True)
        torch.nn.init.normal_(adapter.head[-1].weight, std=.05)
        actor = C.A.F.R.Scorer()
        models = base, adapter, empty, actor, actor, actor
        output = C.score(d, b, models, donors)
        kept = torch.tensor(output["paths"][C.PRIMARY])
        rows = torch.arange(3)
        mask = torch.ones_like(kept, dtype=torch.bool)
        ctx = C.A.context(d, rows, d["q"])
        pred = base(ctx)
        explicit = []
        for src in donors:
            mem = C.A.slots(d, src, d["q"], kept, mask)
            forecast = (pred+adapter(ctx, mem, mask)) @ b["basis"].T+b["offset"]
            explicit.append((forecast-d["target"]).square().mean(-1))
        torch.testing.assert_close(torch.tensor(output["scores"]["alternative_sibling"]),
                                   torch.stack(explicit).mean(0))
        d["actions"][1, 1] += 1
        with self.assertRaises(ValueError):
            C.verify_inputs(d, ctx, donors)

    def test_gates(self):
        draws = np.random.default_rng(100).integers(0, 32, (200, 32))
        cfg = dict(terminal_reduction=.05, earlier_tolerance=.05)
        x = {k: np.ones((3, 32)) for k in (*C.PLANNED, C.PRIMARY)}
        for value, expected in [(.94, True), (.95, False), (.96, False)]:
            x[C.PRIMARY][:] = value
            self.assertEqual(C.paired_stats(x, draws, cfg, "terminal")["passed"], expected)
        x[C.PRIMARY][:] = .92
        x["alternative_sibling"][:] = .91
        self.assertFalse(C.paired_stats(x, draws, cfg, "terminal")["passed"])
        x[C.PRIMARY][:] = 1.05
        self.assertTrue(C.paired_stats(x, draws, cfg, "earlier")["passed"])
        x[C.PRIMARY][:] = 1.06
        self.assertFalse(C.paired_stats(x, draws, cfg, "earlier")["passed"])


if __name__ == "__main__":
    unittest.main()
