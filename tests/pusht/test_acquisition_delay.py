import itertools
import math
import unittest

import numpy as np
import torch

from scripts.aggregate_results import acquisition_delay as R
from scripts.evaluate import acquisition_delay as E
from scripts.train_scorer import acquisition_delay as D
from scripts.train_scorer.acquisition_pusht_test import artificial

A, P, F, X = D.A, D.P, D.F, D.X


class ScheduleTransferTests(unittest.TestCase):
    def test_matching(self):
        tasks = [D.identity(i) for i in range(D.JOBS)]
        self.assertCountEqual(tasks, itertools.product(P.VARIANTS, A.SEEDS, A.SEEDS.values()))
        self.assertEqual(tasks[:6], [(v, s, r) for s, r in A.SEEDS.items() for v in P.VARIANTS])
        fixed, ordered, shuffled = map(P.schedule, D.ARMS)
        self.assertEqual(fixed, [0]*30)
        self.assertEqual(ordered, [t for t in (5, 10, 20, 30, 0) for _ in range(6)])
        self.assertNotEqual(shuffled, ordered)
        self.assertCountEqual(shuffled, ordered)
        self.assertEqual(shuffled[-6:], [0]*6)

    def test_restricted(self):
        for name in ("validation_clocks.pt", "inputs.json", "diagnostic_train.pt", "delay_features_train.npz",
                     "evaluation_only/x.pt", "predictors/x.pt", "bank_long.pt", "observations/1.jpg"):
            with self.assertRaises(PermissionError):
                D.guard("open", [name])
        D.guard("open", ["bank_5.pt"])

    def test_projection(self):
        _, b = artificial()
        q = torch.tensor([50])
        z = torch.randn(1, 63, 132)
        p = torch.tensor([[[7, 8, 9], [8, 9, 10]]])
        previous = P.project(z, q, b, 50)
        new = torch.randn(1, 2, 3, 132)
        observed = P.edit(z, q, b, p, new, previous)
        z[:, 7:10] = new[:, 0]
        z[:, 8:11] = new[:, 1]
        reference = P.project(z, q, b, 50)
        for k in reference:
            torch.testing.assert_close(observed[k], reference[k], rtol=0., atol=0.)
        self.assertFalse(torch.equal(previous["y"][:, 10], observed["y"][:, 10]))
        p[:, 1] += 40
        with self.assertRaises(ValueError):
            P.edit(z, q, b, p, new, previous)
        p[:, 1] = torch.tensor([24, 25, 26])
        baseline = P.project(z, q, b, 50)
        moved = P.edit(z, q, b, p, new, baseline)
        for t, k in ((18, 0), (12, 1)):
            self.assertFalse(torch.equal(baseline["y"][:, t, k], moved["y"][:, t, k]))
            torch.testing.assert_close(baseline["p"][:,t], moved["p"][:,t], rtol=0., atol=0.)
        torch.testing.assert_close(baseline["y"][:,50], moved["y"][:,50], rtol=0., atol=0.)

    def test_delays(self):
        q = torch.tensor([50])
        p = torch.tensor([[[7, 8, 9], [39, 40, 41], [0, 1, 2]]])
        P.check_positions(q, p, [5, "long"])
        with self.assertRaises(ValueError):
            P.check_positions(q, p, [6, "long"])

    def test_shifted_forecasts(self):
        d, b = artificial()
        base, adapter = A.Reader(), A.Reader(True)
        torch.nn.init.normal_(adapter.head[-1].weight, std=.1)
        terminal = A.terminal_table(d, b, base, adapter)[0].mean(-1)
        y = {k:d[k][:,None].expand(-1, 9, *d[k].shape[1:]).clone() for k in ("y", "squared")}
        native, _ = X.tables(d, y, b, base, adapter, terminal)
        y["p"] = d["p"].clone()
        y["p"][:, 0] = 8.
        costs, _ = D.shifted(d, y, b, base, adapter, terminal)
        self.assertFalse(torch.equal(costs[8], native[8]))
        y["y"][0, 7] += 1.
        with self.assertRaises(AssertionError):
            D.shifted(d, y, b, base, adapter, terminal)

    def test_deployment_and_credit(self):
        d, _ = artificial()
        costs = {t:torch.rand(4, math.comb(t-A.R+1, 2)) for t in range(F.FIRST, 9)}
        model = F.R.Scorer(hidden=16)
        marks = torch.arange(3).expand(4, 3)
        reference = X.evaluate(model, d, costs)
        scores, kept = E.score(model, d, costs, marks, True)
        self.assertEqual(kept.tolist(), reference["kept"])
        for i, key in enumerate(("terminal", "early", "mixed")):
            torch.testing.assert_close(scores[:, i], torch.tensor(reference[key]))
        for mixed in (False, True):
            out = E.credit(model, d, costs, marks, mixed)
            grad = [p.grad.clone() for p in model.parameters()]

            def visit(row, t, mem):
                end = int(d["q"][row])
                if t > end:
                    return 0.
                pool = mem + [t-A.R]
                x = A.features(d, torch.tensor([row]), torch.tensor([t]), torch.tensor([pool]))
                prob = model(x)[0].softmax(-1)
                weight = (.5 if mixed else 1.) if t == end else (.5/(end-F.FIRST) if mixed else 0.)
                loss = 0.
                for a in range(3):
                    child = pool[:a]+pool[a+1:]
                    now = costs[t][row, F.pair_id(*child)]
                    loss = loss+prob[a]*(weight*now + visit(row, t+1, child))
                return loss

            expected = torch.stack([visit(i, F.FIRST, [0, 1]) for i in range(4)])
            torch.testing.assert_close(scores[:, 6 if mixed else 4], expected)
            for actual, ref in zip(grad, torch.autograd.grad(expected.mean(), tuple(model.parameters()))):
                torch.testing.assert_close(actual, ref, atol=1e-6, rtol=1e-5)
            for row in out["natural"]:
                record = dict(zip(out["columns"], row))
                self.assertAlmostEqual(sum(record[f"gradient_{j}"] for j in range(3)), 0., places=6)

    def test_paired_controls(self):
        ids = np.repeat(np.arange(32), 3).tolist()
        draws = np.random.default_rng(2).integers(0, 32, (1000, 32))
        packs = []
        for seed in range(3):
            scores = {}
            for k in R.KEYS:
                data = np.zeros((2, 96, 9))
                data[0, :, 2] = np.asarray(ids) + seed + float(k == "mixed_native")
                data[1, :, 2] = np.asarray(ids) + seed - float(k == "mixed_increasing")
                scores[k] = data
            packs.append(dict(families=ids.copy(), final=scores))
        table = R.panel(packs, ids, draws)
        original = table["native"]["mixed"]["mixed"]
        self.assertEqual(original["contrasts"]["native"]["hi"], -1.)
        self.assertEqual(original["contrasts"]["shuffled"]["hi"], 0.)
        self.assertFalse(original["passes"])
        self.assertTrue(table["long"]["mixed"]["mixed"]["passes"])
        packs[1]["families"].reverse()
        with self.assertRaises(ValueError):
            R.panel(packs, ids, draws)


if __name__ == "__main__":
    unittest.main()
