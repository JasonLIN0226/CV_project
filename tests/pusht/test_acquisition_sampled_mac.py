"""Small CPU tests of the Apple GPU sampled-gradient fallback."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.train_scorer import acquisition_sampled_mac as S


class SampledMacTests(unittest.TestCase):
    def setUp(self):
        self.seed = 127
        self.rows = torch.tensor([2, 0, 1])
        g = torch.Generator().manual_seed(113)
        self.d = dict(q=torch.tensor([6, 9, 10]), p=torch.randn(3, 11, 128, generator=g),
                      actions=torch.randn(3, 22, 2, generator=g))
        self.costs = {t: torch.rand(3, math.comb(t-3, 2), generator=g) for t in range(6, 11)}
        torch.random.default_generator.manual_seed(self.seed)
        self.net = S.F.R.Scorer(hidden=16)

    def test_integrated_and_batched_gradient(self):
        self.assertLess(S.P.exact_check(), 1e-12)
        result = S.synthetic(S.CPU)
        self.assertLess(result["gradient"], 2e-5)
        self.assertLess(result["path_error"], 1e-5)

    def test_tape_and_reported_loss(self):
        batch = S.SampledBatch(self.d, self.costs, self.seed)
        rng = torch.Generator().manual_seed(self.seed+51000)
        other = copy.deepcopy(self.net)
        for i in range(2):
            tape = torch.rand(5, 3, 16, generator=rng)
            obj, risk, _ = S.P.surrogate(other, self.d, self.costs, self.rows, tape)
            expected = torch.autograd.grad(obj.mean(), list(other.parameters()))
            loss = batch.loss(self.net, self.rows)
            actual = torch.autograd.grad(loss.mean(), list(self.net.parameters()))
            torch.testing.assert_close(loss, risk.mean(1))
            torch.testing.assert_close(expected, actual, rtol=1e-5, atol=2e-6)
            self.assertEqual(batch.updates, i+1)

    def test_padding_and_input_boundaries(self):
        batch = S.SampledBatch(self.d, self.costs, self.seed)
        padded = {t: torch.where(self.d["q"][:, None] < t, 1.e5, v) for t, v in self.costs.items()}
        other = S.SampledBatch(self.d, padded, self.seed)
        tape = torch.rand(5, 3, 16)
        torch.testing.assert_close(batch.estimate(self.net, self.rows, tape),
                                   other.estimate(self.net, self.rows, tape))
        with self.assertRaises(ValueError):
            batch.loss(self.net, self.rows, tape[:, :, :1])
        self.assertEqual(batch.updates, 0)
        with self.assertRaises(ValueError):
            S.SampledBatch(dict(self.d, y=torch.zeros(1)), self.costs, self.seed)

    def test_training_guard(self):
        for path in ("validation.pt", "evaluation_only/foo.pt", "groups.json", "sampled_17.json",
                     "sampled_43.pt", "targets_29.json", "transfer_29.json", "crossover_17.json",
                     "teacher_frames.pt", "validation_clocks.json", "summary_v5c_2.json"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                S.training_guard("open", [path])
        for path in ("train.pt", "train_clocks.json", "cold_mixed_sampled.json", "cold_mixed_sampled.pt",
                     "acquisition_sampled_mac.py", "protocol.md", "fit.json"):
            S.training_guard("open", [path])

    def test_resume_checks_and_linear_compute(self):
        net = S.F.R.Scorer()
        sig = dict(selector=self.seed)
        data = dict(q=torch.zeros(2880, dtype=torch.long))
        costs = {56: None}
        entry = dict(initial_sha256=S.T.weights(net), parameters=S.A.count(net), paths=16,
                     uniform_seed=self.seed+51000, sampled_paths=1350*64*16, actual_mac=110094291763200,
                     updates=1350, mse=[.1]*30, seconds=1.)
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            S.L.save_arm(dest, S.ARM, sig, net, entry)
            saved, model = S.fit_arm(dest, sig, net, data, costs)
            self.assertEqual(entry, saved)
            self.assertEqual(S.T.weights(model), entry["initial_sha256"])
            self.assertFalse(model.training)
            with self.assertRaises(ValueError):
                S.fit_arm(dest, dict(sig, selector=149), net, data, costs)
            (dest/(S.ARM+".pt")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                S.fit_arm(dest, sig, net, data, costs)


if __name__ == "__main__":
    unittest.main()
