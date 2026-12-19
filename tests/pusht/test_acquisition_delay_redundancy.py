import unittest

import numpy as np

from scripts.aggregate_results import acquisition_delay_redundancy as R


class RedundancyTest(unittest.TestCase):
    def test_hits(self):
        scores = np.zeros((3, 9))
        scores[:, 7:] = [(1, 3), (3, 5), (8, 12)]
        scores[:, 3] = [1, 1, 0]
        marks = np.tile([3, 4, 5], (3, 1))
        result = R.extract(scores, marks)
        np.testing.assert_array_equal(result["count"], [1, 2, 0])
        np.testing.assert_array_equal(result["gap"], [2, 2, 4])
        scores[1, 3] = 0
        with self.assertRaises(AssertionError):
            R.extract(scores, marks)

    def test_transitions_sum(self):
        ids = np.arange(96).reshape(32, 3)
        draws = np.random.default_rng(1).integers(0, 32, (500, 32))
        x = {k:np.ones((3, 96)) for k in ("count", "gap", "final", "early", "mixed")}
        control = {**x, "count":x["count"]*2, "final":x["final"]*2}
        x["count"][:, 48:] = 0
        output = R.audit(control, x, ids, draws)
        self.assertEqual(output["summary"]["delta_two"]["diff"], -1.)
        self.assertEqual(output["summary"]["delta_final"]["diff"], -1.)
        for name in ("2_to_1", "2_to_0"):
            contribution = output["transitions"][name]
            self.assertEqual(contribution["rate"]["diff"], .5)
            self.assertEqual(contribution["contribution"]["final"]["diff"], -.5)
            self.assertEqual(contribution["contribution"]["early"]["diff"], 0.)


if __name__ == "__main__":
    unittest.main()
