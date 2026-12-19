import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_crosscal_search as X


class TestSpeedSearch(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(44)
        self.data = dict(seed=np.arange(96), dx=rng.random((96, 6, 16)),
                         success=rng.random((96, 6, 16, 5)) < .4)

    def test_training_folds_and_disjointness(self):
        for k in range(3):
            data, panel = X.fold(self.data, k, 16)
            np.testing.assert_array_equal(data["seed"], np.delete(np.arange(96), np.arange(32*k, 32*(k+1))))
            stream, goal = X.sample(panel, (5, 11), (8, 14))
            self.assertEqual(stream.shape, (16, 8))
            self.assertEqual(goal.shape, (16, 16, 5))
            np.testing.assert_array_equal(np.sort(stream >> 5), np.tile(np.arange(8), (16, 1)))
            old = X.P.CALIBRATION
            with X.setting((5, 11), (8, 14)):
                model = X.P.Independent(data, "sensitivity")
                decisions, codes = X.lookup(model, stream)
                self.assertEqual(codes.nbytes, 32)
                np.testing.assert_array_equal(decisions[:, [0, 1, 3, 4]],
                                              (codes[:, None] >> (4*np.arange(4))) & 15)
                np.testing.assert_array_equal(decisions[:, 2], model.prior[:, 2].argmax())
            self.assertIs(X.P.CALIBRATION, old)
            trial = X.screen(data, panel, (5, 11), (8, 14))
            self.assertAlmostEqual(trial["gap"], trial["finite"]-max(trial["baselines"].values()))

    def test_candidates_and_ranking(self):
        self.assertEqual(len(set(X.candidates())), len(X.candidates()))
        for a, b in X.candidates():
            self.assertTrue(set(a).isdisjoint(b))
            self.assertTrue(3 <= a[1]-a[0] <= 6 and 3 <= b[1]-b[0] <= 6)
        def row(probe, gaps, recovered):
            folds = [dict(gap=x, history_gain=.2, recovery_gap=recovered, prior_to_ceiling=.25) for x in gaps]
            return X.summarize(probe, (4, 8), folds)
        a = row((6, 10), [.3, .15, .05], .01)
        b = row((7, 10), [.08, .08, .08], .03)
        c = row((5, 9), [.2, .2, .2], -.02)
        self.assertEqual(X.choose([a, b, c]), b)
        self.assertIsNone(X.choose([c]))


if __name__ == "__main__":
    unittest.main()
