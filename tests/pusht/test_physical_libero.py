"""Synthetic checks for paired action values on the LIBERO development screen."""
import unittest
import numpy as np

from scripts.evaluate import physical_libero as sim
from scripts.evaluate import physical_libero_score as score
from scripts.evaluate import physical_libero_e3 as e3
from scripts.evaluate import physical_libero_camera_score as camera


class LiberoChecks(unittest.TestCase):
    def test_menu(self):
        self.assertEqual(len(set(sim.ACTIONS)), 16)
        for k in range(16):
            for target, steps, cap in sim.plan(k):
                self.assertGreater(steps, 0)
                action = sim.control(np.ones(3), target, cap)
                self.assertLessEqual(np.abs(action[:3]).max(), cap)
                self.assertEqual(action[-1], -1.)
                np.testing.assert_array_equal(action[3:6], np.zeros(3))

    def test_shared_optimum_with_several_maximizers(self):
        x = np.zeros((2, 3, 1, 16))
        x[0, :, 0, 14] = 1
        x[0, 0, 0, 0] = 1
        result = score.bounds(x)
        np.testing.assert_allclose(result["no_common_optimum"], [0, 0])
        np.testing.assert_allclose(result["all_fail"], [0, 1])
        np.testing.assert_allclose(result["common_best"], [1, 0])

    def test_mutually_exclusive_actions(self):
        x = np.zeros((1, 3, 1, 16))
        for i in range(3):
            x[0, i, 0, i] = 1
        result = score.bounds(x)
        self.assertAlmostEqual(result["common_best"][0], 1/3)
        self.assertEqual(result["state_best"][0], 1)
        self.assertEqual(result["no_common_optimum"][0], 1)

    def test_fifth_distance_ties(self):
        x = np.zeros((12, 1))
        y = np.zeros((12, 1, 16))
        y[:5, 0, 1] = 1
        y[5:, 0, 4] = 1
        ids, counts = score.predict(x, np.zeros((1, 1)), y)
        self.assertEqual(ids[0, 0], 4)
        self.assertEqual(counts[0], 12)

    def test_no_implicit_access_to_friction_or_label(self):
        row = dict(recent=[[0]*10]*4, probes=[{"signals": [[0]*10]*40}]*3)
        data = score.features([dict(row, mu=.6, success=True), dict(row, mu=1.35, success=False)])
        for m in data.values():
            np.testing.assert_array_equal(m[0], m[1])
        self.assertEqual(data["compact"].shape, (2, 49))

    def test_precision_requires_original_success(self):
        x = {"choices": [dict(position=[0, .210, .9], success=i > 0) for i in range(16)]}
        got = score.outcomes([x])
        self.assertAlmostEqual(got["precision"][0, 1, :].sum(), 15)
        self.assertEqual(got["precision"][0, 0, :].sum(), 0)
        self.assertFalse(got["precision"][0, 1, 0])

    def test_irreversible_and_prefix_only(self):
        rng = np.random.default_rng(242)
        d = rng.integers(1, 1000, (7, 36))
        y = rng.integers(0, 2, (36, 3, 16))
        for g in (None, 0, 1, 2):
            path = e3.write(d, y, g)
            for i, (old, new) in enumerate(zip(path[:-1], path[1:]), 2):
                self.assertTrue(set(new) <= {*old, i})
                altered = d.copy()
                altered[i+1:] = 0
                self.assertEqual(e3.write(altered, y, g)[:i], path[:i])

    def test_rgb_distance_and_peak_memory(self):
        rng = np.random.default_rng(263)
        x = rng.integers(0, 256, (10, 7, 128, 128, 3), dtype=np.uint8)
        d = camera.distance(x, 6)
        expected = ((x[6:, None].astype(np.int64)-x[None, :6])**2).sum((2, 3, 4, 5))
        np.testing.assert_array_equal(d, expected)
        self.assertLessEqual(e3.pool(x, 64)[0].nbytes, e3.LIMIT)
        self.assertEqual(x[0, :2].nbytes+2, e3.LIMIT)

    def test_shared_prefix(self):
        for p in range(4):
            motions = [sim.plan(p*4+k) for k in range(4)]
            self.assertEqual(len({t[0] for t in motions}), 1)
            self.assertEqual(len({t[1] for t in motions}), 4)

    def test_aggregate_reweighting(self):
        draws = np.array([[0, 0], [1, 1], [0, 1]])
        result = score.stats([1., 0.], draws)
        self.assertEqual(result["points"], 50.)
        self.assertAlmostEqual(result["hi"], 97.5)


if __name__ == "__main__":
    unittest.main()
