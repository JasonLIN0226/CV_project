"""Budget variation must preserve two-record decisions and blind late-goal writes."""
import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_capacity as K


class Capacity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5417)
        bins = np.tile(np.arange(16), (16, 1)).T
        y = rng.random((16, 16, 15)) > .65
        self.model = K.E.Local(bins, y)
        speed = np.stack([rng.permutation(16)[:8] for _ in range(9)])
        self.x = (16*speed+rng.integers(16, size=speed.shape)).astype(np.uint8)

    def test_two_byte_original(self):
        old = K.E.C.simple(self.x)
        for key in ("fifo", "first", "random", "coverage", "fastest", "medium_fast"):
            original = np.take_along_axis(self.x, old[key], axis=1)
            np.testing.assert_array_equal(K.retain(self.x, self.model, 2, key), original)
        for key in ("project", "value", "goal_cover"):
            original = K.E.choose(self.x, self.model, "coverage" if key == "goal_cover" else key)
            np.testing.assert_array_equal(K.retain(self.x, self.model, 2, key), original)
        action, memory = K.E.C.reference(self.model, self.x)
        np.testing.assert_array_equal(K.retain(self.x, self.model, 2, "project"), memory)
        np.testing.assert_array_equal(self.model.predict(memory).argmax(1), action)

    def test_irreversible_writes_and_no_extra_metadata(self):
        for size in K.BUDGETS:
            for key in ("project", "goal_cover", "value", "single_gain", "random"):
                previous = self.x[:, :size]
                for end in range(size+1, 9):
                    current = K.retain(self.x[:, :end], self.model, size, key)
                    pool = np.column_stack([previous, self.x[:, end-1]])
                    self.assertEqual(current.nbytes, size*len(self.x))
                    self.assertTrue((current[:, :, None] == pool[:, None, :]).any(2).all())
                    self.assertTrue((np.diff(np.sort(current, 1), axis=1) > 0).all())
                    previous = current
        for key in K.METHODS:
            np.testing.assert_array_equal(K.retain(self.x, self.model, 8, key), self.x)

    def test_ties_delete_oldest_or_keep_earliest_rank(self):
        class Same:
            gains = np.zeros((256, 15))

            def predict(self, tokens):
                return np.ones((len(tokens), 16, 15))

        for size in K.BUDGETS:
            for key in ("project", "goal_cover", "value"):
                np.testing.assert_array_equal(K.retain(self.x, Same(), size, key), self.x[:, -size:])
            np.testing.assert_array_equal(K.retain(self.x, Same(), size, "single_gain"), self.x[:, :size])

    def test_shared_ceiling_cannot_change_with_goal(self):
        class Command:
            calls = 0

            def predict(self, tokens):
                self.calls += len(tokens)
                p = np.zeros((len(tokens), 2, 2))
                p[np.arange(len(tokens)), tokens[:, 0]//16] = 1
                return p

        x = np.array([[0, 16], [0, 16]], dtype=np.uint8)
        y = np.array([[[1, 0], [0, 1]], [[0, 0], [1, 1]]], dtype=bool)
        score, log = K.privileged(x, y, Command(), 1)
        np.testing.assert_array_equal(score, [.5, 1.])
        self.assertEqual(log["choices"], [0, 1])
        self.assertEqual(log["ties"], 1)
        self.assertEqual(log["calls_per_stream"], 2)

    def test_exact_calls_and_empty_recent(self):
        y = np.zeros((len(self.x), 16, 15), dtype=bool)
        for size in K.BUDGETS:
            for key, count in (("project", size+2), ("value", size+1), ("goal_cover", 0)):
                _, log = K.evaluate(self.x, y, self.model, size, key)
                self.assertEqual(log["calls_per_stream"], 1+(8-size)*count)
        recent, _ = K.evaluate(self.x, y, self.model, 0, "recent")
        empty, log = K.privileged(self.x, y, self.model, 0)
        np.testing.assert_array_equal(recent, empty)
        self.assertEqual(log["subsets"], 1)
        for size in (-1, 0, 9):
            with self.assertRaises(ValueError):
                K.retain(self.x, self.model, size, "project")


if __name__ == "__main__":
    unittest.main()
