"""Synthetic checks for the two-byte calibration filters."""
import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_filter as f


class TestFilters(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        self.x = rng.integers(0, 16, (24, 16), dtype=np.uint8)
        self.y = rng.integers(0, 2, (24, 16, 3)).astype(float)
        self.stream = rng.integers(0, 256, (35, 8), dtype=np.uint8)

    def test_exhaustive_posterior_round_trip(self):
        counts = f.codebook()
        self.assertEqual(counts.shape, (53130, 6))
        self.assertTrue(np.all(counts.sum(1) == 20))
        self.assertFalse(counts.flags.writeable)
        np.testing.assert_array_equal(f.encode(counts/20.), np.arange(53130))
        np.testing.assert_array_equal(counts[f.encode(np.full((1, 6), 1/6))], [[4, 4, 3, 3, 3, 3]])
        with self.assertRaises(ValueError):
            f.encode(np.full((1, 6), .05))

    def test_response_intersection_and_ties(self):
        model = f.Support(self.x, self.y)
        self.assertFalse(model.metrics["cap_hit"])
        for row in self.stream:
            state = model.initial(1)
            mask = np.ones(len(self.x), dtype=bool)
            for token in row:
                bins = self.x[:, int(token)//16]
                nearest = min(bins[mask], key=lambda x:(abs(int(x)-int(token)%16), int(x)))
                mask &= bins == nearest
                state = model.step(state, np.array([token], np.uint8))
                np.testing.assert_allclose(model.decode(state)[0], self.y[mask].mean(0))
        features = np.array([[1]*16, [5]*16, [5]*16], np.uint8)
        rewards = self.y[:3]
        pick = np.array([[3], [5]], np.uint8)
        expected = np.stack([rewards[0], rewards[1:].mean(0)])
        np.testing.assert_allclose(f.predict(features, rewards, pick), expected)

    def test_cap_never_rebuilds_at_evaluation(self):
        model = f.Support(self.x, self.y, limit=1)
        self.assertTrue(model.metrics["cap_hit"])
        state = model.initial(len(self.stream))
        for t in self.stream.T:
            state = model.step(state, t)
        np.testing.assert_array_equal(state, 0)
        self.assertEqual(len(model.index), 1)
        np.testing.assert_allclose(model.decode(state)[0], self.y.mean(0))
        with self.assertRaises(ValueError):
            f.Support(self.x, self.y, limit=65537)

    def test_budget_prefix_and_single_record_resumption(self):
        for model in (f.Prototype(self.x, self.y, 17), f.Support(self.x, self.y)):
            state = model.initial(len(self.stream))
            for token in self.stream.T:
                before = state.copy()
                state = model.step(state, token)
                self.assertEqual(state.nbytes, 2*len(self.stream))
                restored = np.frombuffer(before.tobytes(), dtype=np.uint16)
                np.testing.assert_array_equal(state, model.step(restored, token))
            np.testing.assert_array_equal(model.decode(state), model.decode(state[::-1])[::-1])
            with self.assertRaises(ValueError):
                model.step(state.astype(int), self.stream[:, 0])
            with self.assertRaises(ValueError):
                model.step(state, self.stream[:, 0].astype(int))

    def test_no_split_order_or_query_dependence(self):
        for method in ("support", "prototype"):
            original = f.fit(self.x, self.y, self.stream, method)
            more = np.vstack([self.stream[::-1], ~self.stream])
            reverse = f.fit(self.x[::-1], self.y[::-1], more, method)
            for k in ("decisions", "state", "scores"):
                np.testing.assert_array_equal(original[k], reverse[k][:len(self.stream)][::-1])
            self.assertEqual(original["bytes"], 2)
            self.assertEqual(original["writes"], self.stream.size)
            self.assertEqual(original["action_tables"], len(self.stream))
            np.testing.assert_array_equal(original["decisions"], original["scores"].argmax(1))
            self.assertTrue(np.all((0 <= original["scores"]) & (original["scores"] <= 1)))
            x = np.zeros((3, 16), np.uint8)
            y = np.ones((3, 16, 5))
            singleton = f.predict(x, y, self.stream, method)
            np.testing.assert_array_equal(singleton, 1.)

    def test_reject_invalid_data(self):
        x, y, z = self.x, self.y, self.stream
        for args in ((x, y, z.astype(float)), (x.astype(int)-20, y, z), (x[:, :-1], y, z),
                     (x, y[:1], z), (x, y+np.nan, z), (x, y*3, z), (x, y, z[:0]),
                     (x, y, z, "none"), (x, y, z, "prototype", -1)):
            with self.assertRaises(ValueError):
                f.fit(*args)


if __name__ == "__main__":
    unittest.main()
