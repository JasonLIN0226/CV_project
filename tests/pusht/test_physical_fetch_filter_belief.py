"""Synthetic checks for the projected response filter."""
import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_filter_belief as B


class BeliefTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(201)
        self.bins = rng.integers(0, 16, (64, 16)).astype(np.uint8)
        self.y = rng.random((64, 16, 3))
        self.dev = rng.integers(0, 256, (48, 8), dtype=np.uint8)

    def test_single_trial_is_exact_empirical_update(self):
        model = B.Belief(self.bins, self.y, 17, 257)
        x = np.arange(256, dtype=np.uint8)
        state = model.step(model.initial(256), x)
        pred = model.decode(state)
        for token in range(256):
            dist = self.bins[:, token//16].astype(float)-token%16
            weights = np.exp(-1.3*dist**2)
            expected = np.average(self.y, axis=0, weights=weights)
            np.testing.assert_allclose(pred[token], expected, rtol=0, atol=1e-12)

    def test_projection_and_prefix_resume(self):
        model = B.Belief(self.bins, self.y, 43, 380)
        state = model.initial(len(self.dev))
        for tok in self.dev.T:
            before = state.copy()
            state = model.step(state, tok)
            self.assertEqual(state.nbytes, 2*len(self.dev))
            self.assertEqual(state.dtype, np.uint16)
            restored = np.frombuffer(before.tobytes(), np.uint16)
            individual = np.array([model.step(restored[i:i+1], tok[i:i+1])[0] for i in range(len(tok))])
            np.testing.assert_array_equal(individual, state)
            weights = B.root_mass(model.code[before]+model.error[tok])
            affinity = weights@B.root_mass(model.code).T
            np.testing.assert_allclose(affinity[np.arange(len(state)),state],
                                       affinity.max(1), atol=1e-6, rtol=0)

    def test_row_permutation_and_goal_count(self):
        a = B.fit(self.bins, self.y, self.dev)
        b = B.fit(self.bins[::-1], self.y[::-1], self.dev[::-1])
        self.assertEqual(a["scores"].shape, (len(self.dev), 16, 3))
        self.assertEqual(a["states"], 16384)
        self.assertEqual(a["writes"], self.dev.size)
        self.assertEqual(a["action_tables"], len(self.dev))
        self.assertEqual(a["seed"], 17)
        np.testing.assert_array_equal(a["scores"], b["scores"][::-1])
        np.testing.assert_array_equal(a["decisions"], a["scores"].argmax(1))
        c = B.fit(self.bins, self.y.repeat(2, axis=2), self.dev)
        np.testing.assert_array_equal(c["state"], a["state"])
        np.testing.assert_array_equal(c["decisions"], a["decisions"].repeat(2, axis=1))

    def test_equal_priors_and_extreme_errors(self):
        model = B.Belief(np.zeros_like(self.bins), self.y, 17, 257)
        state = model.initial(len(self.dev))
        for _ in range(20):
            state = model.step(state, np.full(len(state), 255, dtype=np.uint8))
            np.testing.assert_array_equal(state, 0)
        np.testing.assert_allclose(model.decode(state)[0], self.y.mean(0))
        with self.assertRaises(ValueError):
            B.fit(self.bins, self.y, self.dev.astype(float))
        with self.assertRaises(ValueError):
            B.Belief(self.bins, self.y, 17, 65537)
        with self.assertRaises(ValueError):
            B.fit(self.bins, self.y, self.dev, seed=-1)


if __name__ == "__main__":
    unittest.main()
