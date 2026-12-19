import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_crosscal_diagnosis as D


class DiagnosisTest(unittest.TestCase):
    def test_projection_uses_forecasts_and_shares_a_pair_across_goals(self):
        class Model:
            def predict(self, x):
                states = np.zeros((len(x), 16, 5))
                for i in range(5):
                    states[:, i, i] = (x == i).any(1)*(i+1)/5
                states[:, 15] = .01
                return states

        x = np.tile(np.arange(8), (144, 1))
        y = np.zeros((144, 16, 5), bool)
        y[:, 0, 0] = y[:, 1, 1] = True
        decisions = Model().predict(x[:, :2]).argmax(1)
        result, pair, actions = D.project(Model(), x, y, decisions)
        _, inverted, other_actions = D.project(Model(), x, ~y, decisions)
        np.testing.assert_array_equal(pair, inverted)
        np.testing.assert_array_equal(actions, other_actions)
        np.testing.assert_array_equal(pair, np.tile([3, 4], (144, 1)))
        np.testing.assert_array_equal(actions, np.tile([15, 15, 15, 3, 4], (144, 1)))
        np.testing.assert_allclose(result["factual_irreversibility"], -.4)
        np.testing.assert_allclose(result["privileged_minus_projected"], .4)
        self.assertTrue(np.all(result["estimated_irreversibility"] > 0))

    def test_distinguish_action_changes_and_success_changes(self):
        y = np.zeros((144, 16, 5), bool)
        y[:, 0, 0] = y[:, 1, 1] = True
        policy = np.zeros((144, 5), int)
        other = np.tile([1, 1, 1, 0, 0], (144, 1))
        delta = D.differences(y, policy, other)
        for k, target in {"changed":.6, "gained":.2, "lost":.2, "tied":.2}.items():
            np.testing.assert_allclose(delta[k], target)


if __name__ == "__main__":
    unittest.main()
