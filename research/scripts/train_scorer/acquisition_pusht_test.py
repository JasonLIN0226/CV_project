"""Short-trajectory checks for the observation-only PushT acquisition study."""
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.prepare_data import acquisition_pusht as P
from scripts.train_scorer import acquisition_pusht as A


def artificial():
    torch.manual_seed(13)
    q = torch.tensor([7, 8, 8, 7])
    z = torch.randn(len(q), 21, 132)
    actions = torch.randn(len(q), 20, 2)
    b = dict(mean=torch.zeros(132), std=torch.ones(132), center=torch.zeros(132),
             proj=torch.eye(132, A.RANK), basis=torch.eye(132, A.RANK),
             offset=torch.randn(2, 132), gram=torch.eye(A.RANK))
    d = P.transform(q, z, actions, b)
    d["target"] = torch.stack([z[torch.arange(len(q)), q + h] - z[torch.arange(len(q)), q] for h in A.HORIZONS], 1)
    return d, b


class InputTests(unittest.TestCase):
    def test_train_has_no_private_fields(self):
        d, _ = artificial()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.pt"
            torch.save(d, path)
            with self.assertRaises(ValueError):
                A.read_train(path, "cpu")
            del d["target"]
            torch.save(d, path)
            self.assertEqual(set(A.read_train(path, "cpu")), A.TRAIN_KEYS)
        for folder in ["predictors", "evaluation_only"]:
            with self.assertRaises(PermissionError):
                P.block_private("open", [folder + "/x"])
        with self.assertRaises(ValueError):
            P.split([dict(split=s, family_id="duplicate") for s in ("train", "validation")])

    def test_no_history_metadata_in_empty(self):
        d, _ = artificial()
        rows = torch.arange(len(d["q"]))
        idx, mask = A.slot_indices(d["q"], "empty")
        self.assertFalse(mask.any())
        self.assertFalse(A.slots(d, rows, d["q"], idx, mask).any())
        for mode in ("diverse", "fifo", "full"):
            idx, mask = A.slot_indices(d["q"], mode)
            self.assertTrue(((idx <= d["q"][:, None] - A.R) | ~mask).all())

    def test_no_future_inputs(self):
        d, _ = artificial()
        idx = torch.tensor([[0, 1, 2]])
        row = torch.tensor([0])
        t = torch.tensor([6])
        x = A.features(d, row, t, idx)
        d["p"][:, 7:] = 9
        d["actions"][:, 6:] = 9
        d["y"][:] = 9
        torch.testing.assert_close(A.features(d, row, t, idx), x, atol=0, rtol=0)

    def test_table_matches_direct_decode(self):
        d, b = artificial()
        recent, adapter = A.Reader(), A.Reader(True)
        self.assertFalse(adapter.head[-1].weight.any())
        torch.nn.init.normal_(adapter.head[-1].weight, std=.05)
        values, n = A.terminal_table(d, b, recent, adapter)
        count = 0
        for row, q in enumerate(d["q"]):
            i, j = A.F.pairs(int(q) - A.R + 1, q.device)
            indices = torch.stack((i, j), 1)
            rows = torch.full((len(i),), row)
            t = q.expand(len(i))
            mask = torch.ones_like(indices, dtype=torch.bool)
            ctx, mem = A.context(d, rows, t), A.slots(d, rows, t, indices, mask)
            pred = recent(ctx) + adapter(ctx, mem, mask)
            full_error = (pred @ b["basis"].T + b["offset"] - d["target"][row]).square().mean(-1)
            torch.testing.assert_close(values[row, :len(i)], full_error, atol=2e-6, rtol=2e-6)
            count += len(i)
        self.assertEqual(n, count)

    def test_dp_value_and_gradient(self):
        d, _ = artificial()
        model = A.F.R.Scorer(hidden=16)
        costs = torch.rand(4, 10)
        risk = A.risk(model, d, costs, torch.arange(4), 8)

        def visit(row, t, mem):
            if t > d["q"][row]:
                return costs[row, A.F.pair_id(*mem)]
            pool = mem + [t - A.R]
            x = A.features(d, torch.tensor([row]), torch.tensor([t]), torch.tensor([pool]))
            probs = model(x)[0].softmax(-1)
            return sum(probs[k] * visit(row, t + 1, pool[:k] + pool[k+1:]) for k in range(3))

        truth = torch.stack([visit(row, A.F.FIRST, [0, 1]) for row in range(4)])
        torch.testing.assert_close(risk, truth, atol=1e-6, rtol=1e-6)
        a = torch.autograd.grad(risk.sum(), tuple(model.parameters()))
        b = torch.autograd.grad(truth.sum(), tuple(model.parameters()))
        for actual, expected in zip(a, b):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
