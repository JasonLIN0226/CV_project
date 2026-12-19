import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_baselines as b


class FrozenLearnedControlsTest(unittest.TestCase):
    def test_all_native_pairs_and_scores_are_required(self):
        expected = dict(kept=[[0, 2]] * 96, terminal=[1.] * 96)
        measured = dict(kept=expected["kept"].copy(), loss=[1.000001] * 96)
        self.assertLess(b.check_native("test", measured, expected), b.C.TOL)
        measured["kept"][-1] = [0, 3]
        with self.assertRaisesRegex(ValueError, "rows .*95"):
            b.check_native("test", measured, expected)
        measured["kept"] = expected["kept"]
        measured["loss"][0] = 1.001
        with self.assertRaisesRegex(ValueError, "maximum absolute"):
            b.check_native("test", measured, expected)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            b.check_native("test", dict(kept=[]), expected)

    def test_complete_stages_include_all_warm_receipts(self):
        with patch.object(b.C, "complete", side_effect=lambda _: {}), patch.object(b.C, "receipt") as receipt:
            b.frozen_grid("cpu")
            receipt.assert_not_called()
            warm = {(v, "warm4", seed) for v in b.G.NAMES for seed in b.G.SEEDS}
            for stage in ("paired", "all"):
                self.assertEqual(set(b.frozen_grid(stage)), warm)
                self.assertEqual(receipt.call_count, 6)
                receipt.reset_mock()
        self.assertEqual(set(b.STAGES["all"]), {*b.G.ARMS, "warm4"})
        self.assertEqual(b.matched("cold4"), b.matched("cold16"))
        self.assertEqual(b.matched("warm4"), b.matched("mixed16"))
        self.assertNotEqual(b.matched("cold4"), b.matched("warm4"))

    @torch.no_grad()
    def test_pafu_ties_use_original_eviction_and_cost(self):
        torch.manual_seed(927)
        q = torch.tensor([70, 251])
        d = dict(q=q, p=torch.randn(2, 252, b.A.RANK), actions=torch.zeros(2, 263, 2))
        views = b.P.views(d)
        marks = torch.tensor([[2, 3, 4], [246, 247, 248]])
        base, adapter = b.A.Reader().eval(), b.A.Reader(True).eval()
        adapter.head[-1].weight.normal_()
        basis = dict(basis=torch.eye(132, b.A.RANK), offset=torch.randn(2, 132))
        truth = torch.randn(2, 2, 132)
        rows = torch.arange(2)
        ctx = b.A.context(d, rows, q)
        pair, mask = b.A.slot_indices(q, "fifo")
        slots = b.A.slots(d, rows, q, pair, mask)
        predicted = (base(ctx) + adapter(ctx, slots, mask)) @ basis["basis"].T + basis["offset"]
        exact = (predicted - truth).square().mean(-1)
        for key, head in [("pafu_write", b.P.O.pafu.SalienceHead(3*b.A.RANK)),
                          ("pafu_rescore", b.P.O.pafu_repo.SalienceStudent(5*b.A.RANK+1))]:
            for p in head.parameters():
                p.zero_()
            out = b.learned_score(d, (base, adapter), basis, truth, views, marks, key, head.eval(), True)
            self.assertEqual(out["kept"], pair.tolist())
            self.assertEqual(out["hit"], [0, 1])
            torch.testing.assert_close(torch.tensor(out["horizon"]), exact)

    def test_paired_differences_and_distractor_contrast(self):
        arms = b.STAGES["all"]
        methods = dict.fromkeys((*b.H.CONTROLS, *b.H.OLD, *b.T.ARMS, *b.P.ARMS, *arms))
        raw = []
        for seed in range(3):
            scenarios = {}
            for condition, delay in zip(b.SCENES, [0, 1, 2, 4, 8]):
                cell = {}
                for key in methods:
                    x = np.arange(96) + seed + delay
                    h6 = x + (key == "cold4") * (np.arange(96) // 3)
                    h12 = 2*x + (key == "cold4") * 2
                    cell[key] = dict(horizon=np.column_stack((h6, h12)).tolist(), hit=[int(key == "cold4")] * 96)
                scenarios[condition] = cell
            raw.append(scenarios)
        samples = np.array([np.zeros(32), np.full(32, 31)], dtype=int)
        with patch.object(b.G, "WEIGHTS", samples):
            summary = b.summarize(raw, arms)
        case = summary["dynamic192"]
        paired = case["differences"]["cold4"]["cold_mixed_imitate"]
        self.assertEqual(paired["h6"]["families"], list(range(32)))
        self.assertEqual(paired["h12"]["mean"], 2)
        self.assertEqual(paired["mse"]["mean"], 8.75)
        self.assertEqual(paired["hit"]["mean"], 1.)
        self.assertNotIn("hit", case["differences"]["cold4"]["recent"])
        np.testing.assert_allclose(paired["h6"]["ci"], [0.775, 30.225])
        self.assertEqual(case["changes"]["static192"]["cold4"]["mse"]["mean"], 9.)
        self.assertEqual(case["changes"]["native"]["cold4"]["mse"]["mean"], 12.)
        stage = dict(summary=summary, replayed=96, max_native_error=0.)
        result = dict(arms=arms, data={b.D.V: stage})
        json.dumps(result, allow_nan=False)
        rendered = b.render(result)
        for name in methods:
            self.assertIn(b.LABELS[name], rendered)


if __name__ == "__main__":
    unittest.main()
