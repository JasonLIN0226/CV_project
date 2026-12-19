"""Validate joint terminal risk and gradients against explicit short-trajectory enumeration."""
import unittest

import torch

from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_extra as E
from scripts.train_scorer.acquisition_pusht_test import artificial


class ExtraTests(unittest.TestCase):
    def test_attention(self):
        d, b = artificial()
        base = A.Reader().requires_grad_(False)
        model = E.Attention(base)
        torch.nn.init.normal_(model.head[-1].weight, std=.05)
        scores = E.table(d, b, base, model)
        for r, q in enumerate(d["q"]):
            i, j = A.F.pairs(int(q) - A.R + 1, q.device)
            idx = torch.stack((i, j), 1)
            mask = torch.ones_like(idx, dtype=torch.bool)
            rows, times = torch.full_like(i, r), q.expand_as(i)
            ctx = A.context(d, rows, times)
            mem = A.slots(d, rows, times, idx, mask)
            coeff = base(ctx) + model(ctx, mem, mask)
            diff = coeff @ b["basis"].T + b["offset"] - d["target"][r]
            torch.testing.assert_close(scores[r, :len(i)], diff.square().mean(-1))
            self.assertFalse(scores[r, len(i):].any())
            mask[:, 0] = False
            masked = model(ctx, mem, mask)
            mem[:, 0] = 123.
            torch.testing.assert_close(masked, model(ctx, mem, mask))
            mask.zero_()
            torch.testing.assert_close(model(ctx, mem, mask), model(ctx, 0.*mem, mask))

    def test_joint_gradient(self):
        d, b = artificial()
        base, reader, actor = A.Reader(), A.Reader(True), A.F.R.Scorer(hidden=16)
        torch.nn.init.normal_(reader.head[-1].weight, std=.05)
        rows, local = torch.tensor([2, 3, 0]), torch.arange(3)
        loss = E.loss_for_batch(d, b, base, reader, actor, rows, local, 8)

        def visit(row, t, mem):
            if t > d["q"][row]:
                q = d["q"][row]
                idx = torch.tensor([mem])
                mask = torch.ones_like(idx, dtype=torch.bool)
                ctx = A.context(d, row, q)
                slots = A.slots(d, row, q, idx, mask)
                coeff = base(ctx) + reader(ctx, slots, mask)
                return (coeff @ b["basis"].T + b["offset"] - d["target"][row]).square().mean()
            pool = mem + [t-A.R]
            x = A.features(d, row, torch.tensor([t]), torch.tensor([pool]))
            p = actor(x).softmax(-1)[0]
            return sum(p[k] * visit(row, t+1, pool[:k]+pool[k+1:]) for k in range(3))

        truth = torch.stack([visit(row, A.F.FIRST, [0, 1]) for row in rows.split(1)]).mean()
        torch.testing.assert_close(loss, truth, atol=1e-6, rtol=1e-6)
        params = [p for model in (base, reader, actor) for p in model.parameters()]
        actual = torch.autograd.grad(loss, params)
        expected = torch.autograd.grad(truth, params)
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)

    def test_joint_empty(self):
        d, b = artificial()
        base, reader = A.Reader(), A.Reader(True)
        torch.nn.init.normal_(reader.head[-1].weight, std=.05)
        rows = torch.arange(len(d["q"]))
        x = E.loss_for_batch(d, b, base, reader, None, rows, rows, 8)
        for r, t in enumerate(d["q"].tolist()):
            d["p"][r, :t-A.R+1] *= 100.
        y = E.loss_for_batch(d, b, base, reader, None, rows, rows, 8)
        torch.testing.assert_close(x, y, atol=0., rtol=0.)


if __name__ == "__main__":
    unittest.main()
