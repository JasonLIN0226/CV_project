"""Independent short-stream properties of the PushT reader updates."""
import copy
import unittest
from unittest.mock import patch

import torch

from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_rounds as C
from scripts.train_scorer.acquisition_pusht_test import artificial


class RoundTests(unittest.TestCase):
    def test_guard(self):
        for name in ["inputs.json", "validation.pt", "groups.json", "evaluation_only/x", "diagnostic.json",
                     "runs/diagnostics/reader.pt", "diagnostic.py", C.TORCH_PACKAGE / "diagnostic.json"]:
            with self.assertRaises(PermissionError):
                C.guard("open", (name,))
        C.guard("open", (C.TORCH_PACKAGE / "onnx/_internal/diagnostics/__init__.py",))
        C.guard("open", ("early.pt",))

    def test_streams(self):
        d, _ = artificial()
        model = A.F.R.Scorer()
        for fixed in [True, False]:
            sample = C.paired_trace(d, model, torch.Generator().manual_seed(17), fixed, gap=1)
            for row, q in enumerate(d["q"]):
                first, last = sample[row].tolist()
                self.assertTrue(set(last) <= (set(first) | {int(q)-A.R}))
                for i, j in first, last:
                    self.assertTrue(0 <= i < j <= q - A.R)

    def test_optimized_read_is_causal(self):
        d, _ = artificial()
        class Fixed:
            def __call__(self, x):
                return torch.tensor([[50., -50., -50.]]).expand(len(x), -1)
        histories = C.paired_trace(d, Fixed(), torch.Generator().manual_seed(67), gap=1)
        self.assertTrue((histories[:, 1, :] == torch.stack([d["q"] - A.R - 1, d["q"] - A.R], 1)).all())
        self.assertTrue((histories[:, 0, :] == histories[:, 1, :] - 1).all())

    def test_update_keeps_backbone_and_actor_fixed(self):
        d, b = artificial()
        d["q"] += 20
        d["p"] = d["p"].repeat(1, 4, 1)
        d["actions"] = d["actions"].repeat(1, 3, 1)
        d.update(early_y=d["y"], early_squared=d["squared"])
        recent = A.Reader().eval().requires_grad_(False)
        actor = A.F.R.Scorer().eval().requires_grad_(False)
        initial = A.Reader(True)
        before = [x.clone() for m in (recent, actor) for x in m.parameters()]
        for fixed in [False, True]:
            reader = copy.deepcopy(initial)
            with patch.object(C, "EPOCHS", 2):
                result = C.update_reader(d, b, recent, reader, actor, fixed, 61)
            self.assertEqual(result["updates"], 2)
            self.assertEqual(result["adapter_calls"], 16)
            self.assertGreater(reader.head[-1].weight.abs().sum().item(), 0)
            self.assertFalse(reader.training)
            after = [x for m in (recent, actor) for x in m.parameters()]
            for x, y in zip(before, after):
                self.assertTrue(torch.equal(x, y))


if __name__ == "__main__":
    unittest.main()
