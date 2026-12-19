"""Finite-table E3 checks using synthetic labels and archived metadata only."""
import itertools
from pathlib import Path
import unittest

import numpy as np

from scripts.evaluate import physical_budget_bound as b


class BoundsTests(unittest.TestCase):
    def test_pins(self):
        root = Path(__file__).resolve().parents[2]
        _, _, seeds = b.sources(root, root/"runs"/"physical_qualification_20261212")
        self.assertEqual(len(seeds), 32)
        with self.assertRaises(ValueError):
            b.checked(root/"runs"/b.STUDY/"bound_protocol.md", b.ARCHIVE)

    def test_action_identity_and_invalid_ids(self):
        labels = np.zeros((192, 16, 5), dtype=int)
        ids = np.zeros((3, 192, 5), dtype=int)
        labels[21, 14, 2] = 1
        ids[1, 21, 2] = 14
        x = b.outcomes(ids, labels)
        self.assertEqual(x.sum(), 1)
        self.assertEqual(x[1, 1, 3, 2, 1], 1)
        ids[2, 0, 0] = -1
        with self.assertRaises(ValueError):
            b.outcomes(ids, labels)

    def test_address_cannot_depend_on_goal_or_target(self):
        c = np.ones((1, 2, 6, 5, 3), dtype=int)
        r = np.zeros_like(c)
        r[:, 0, :, :2] = 1
        r[:, 1, :, 2:] = 1
        out = b.counts(c, r, c, r)
        np.testing.assert_array_equal(out["store_A"], 8)
        np.testing.assert_array_equal(out["store_B"], 7)
        # Switching the address per angle or on seeing the target would yield 10.
        np.testing.assert_array_equal(out["adaptive"], 8)

    def test_independent_sibling_product(self):
        c = np.ones((1, 2, 6, 5, 3), dtype=int)
        r = np.zeros_like(c)
        r[:, :, :3] = 1
        out = b.counts(c, r, c, r)
        self.assertEqual(out["adaptive"].shape, (1, 6, 6, 3))
        self.assertEqual(out["adaptive"].mean(), 8.75)
        self.assertEqual(np.diagonal(out["adaptive"], axis1=1, axis2=2).mean(), 7.5)

    def test_brute_force_envelope_and_family_intervals(self):
        rng = np.random.default_rng(53)
        c = np.repeat(rng.integers(0, 2, (4, 2, 6, 5, 1)), 3, axis=4)
        r, f, s = [c*rng.integers(0, 2, c.shape) for _ in range(3)]
        brute = np.empty((4, 6, 6, 3), dtype=int)
        for pair, i, j, seed in itertools.product(range(4), range(6), range(6), range(3)):
            def success(address):
                return sum((c if target == address else r)[pair, target, sibling, goal, seed]
                           for target, sibling in enumerate((i, j)) for goal in range(5))
            brute[pair, i, j, seed] = max(success(0), success(1))
        scores = dict(ceiling=c, recent=r, full=f, byte_tail=s)
        result = b.report(scores, range(8))
        self.assertEqual(result["total_trials"], 4*36*3*10)
        self.assertEqual(result["trials_per_family"], 36*3*10)
        np.testing.assert_array_equal([d["successes"]["adaptive"] for d in result["by_family"]],
                                      brute.sum((1, 2, 3)))
        gap = brute.mean((1, 2, 3))/10 - s.mean((1, 2, 3, 4))
        draws = np.random.default_rng(12012).integers(0, 4, (20000, 4))
        ci = np.percentile(gap[draws].mean(1), [2.5, 97.5])
        b.close(result["bounds"]["adaptive"]["paired"]["bound_minus_byte_tail"], [gap.mean(), *ci])

    def test_strict_gate_and_bad_ceiling(self):
        recent, full, simple = (np.array([n]) for n in (0, 10, 6))
        self.assertFalse(b.gate(np.array([7]), recent, full, simple)["excluded"])
        self.assertTrue(b.gate(np.array([6]), recent, full, simple)["margin_excluded"])
        self.assertTrue(b.gate(np.array([6]), recent, full, simple)["recovery_excluded"])
        x = np.zeros((1, 2, 6, 5, 3), dtype=int)
        with self.assertRaises(ValueError):
            b.counts(x, 1-x, x, x)


if __name__ == "__main__":
    unittest.main()
