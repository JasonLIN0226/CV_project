import itertools
import unittest

import torch

from scripts.evaluate import acquisition_clock_controls as C
from scripts.train_scorer import acquisition_pusht as A


class ClockTest(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(1123)
        self.q = torch.full((3,), C.FIRST+2)
        self.d = dict(p=torch.randn(3, 10, A.RANK, generator=self.rng), q=self.q,
                      actions=torch.randn(3, 22, 2, generator=self.rng))

    def test_clock_weights_ignore_padding(self):
        values = torch.tensor([[[2., 4.], [4., 8.], [90., 90.], [90., 90.]],
                               [[1., 3.], [4., 8.], [1., 9.], [0., 2.]]])
        scores = C.collapse(values, torch.tensor([C.FIRST+1, C.FIRST+3]))
        for name, expected in (("early", [3., 13/3]), ("terminal", [6., 1.]), ("mixed", [4.5, 8/3])):
            actual = torch.as_tensor(scores[name]).double()
            if actual.ndim == 2:
                actual = actual.mean(1)
            torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.double))

    def test_only_eligible_content_changes_selection(self):
        old = C.indices(self.d)
        for name, expected in (("fifo", [3, 4]), ("first", [0, 1]), ("spread", [0, 4])):
            torch.testing.assert_close(old[name], torch.tensor([expected]*3))
        memory = torch.tensor([[0, 1]]*3)
        for nxt in range(2, 5):
            pool = torch.cat((memory, torch.full((3, 1), nxt)), dim=1)
            scores = []
            for row, triples in enumerate(pool):
                p = self.d["p"][row, triples]
                scores.append([float((p[i]-p[j]).square().sum()) for i, j in ((1, 2), (0, 2), (0, 1))])
            drop = torch.tensor(scores).argmax(1)
            memory = pool[torch.arange(3)[None, :] != drop[:, None]].reshape(3, 2)
        torch.testing.assert_close(old["max_distance"], memory)
        self.d["p"][:, 5:] = 1e4
        self.d["actions"].fill_(1e4)
        for key, pair in C.indices(self.d).items():
            torch.testing.assert_close(pair, old[key])

    @torch.no_grad()
    def test_enumerated_losses_match_direct_predictions(self):
        y = torch.randn(3, 2, A.RANK, generator=self.rng)
        d = dict(self.d, y=y, squared=y.square().sum(-1))
        b = dict(gram=torch.eye(A.RANK), mean=torch.zeros(A.RANK), basis=torch.eye(A.RANK),
                 offset=torch.zeros(A.RANK))
        with torch.random.fork_rng():
            torch.manual_seed(171)
            base, empty, adapter = A.Reader(), A.Reader(True), A.Reader(True)
            for model in (empty, adapter):
                model.head[-1].weight.normal_(std=0.1)
        scores, pairs, calls, err = C.clock(d, b, base, empty, adapter)
        self.assertEqual(calls, 30)
        self.assertLess(err, 5e-5)
        rows = torch.arange(3)
        ctx = A.context(d, rows, self.q)

        def direct(idx, model=adapter, active=True):
            valid = torch.full_like(idx, active, dtype=torch.bool)
            features = A.slots(d, rows, self.q, idx, valid)
            pred = base(ctx)+model(ctx, features, valid)
            return (pred-y).square().mean(-1)

        legal = [direct(torch.tensor([p]*3)) for p in itertools.combinations(range(5), 2)]
        null = torch.zeros((3, 2), dtype=torch.long)
        cases = {"uniform": torch.stack(legal).mean(0), "masked": direct(null, active=False),
                 "full": direct(torch.arange(5).expand(3, -1)), "A-empty": direct(null, empty, False),
                 "A0": (base(ctx)-y).square().mean(-1)}
        cases.update({k: direct(p) for k, p in pairs.items()})
        self.assertEqual(set(cases), set(C.ARMS))
        for key, expected in cases.items():
            torch.testing.assert_close(scores[key].double(), expected.double(), rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
