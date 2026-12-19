"""The collision inverse sensor should only see the selected single-puck probes."""
import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_impact_probes as I


class ImpactProbes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(32)
        self.history = self.rng.normal(size=(4, 2, 4, 9))
        self.paths = self.rng.normal(size=(4, 2, 3, 8, 26, 18))
        self.order = np.stack([self.rng.permutation(16) for _ in range(4)])

    def test_active_positions_only(self):
        x = I.displacement(self.history, self.paths)
        other = self.paths.copy()
        other[:, 0, ..., 6] += 20
        other[:, 1, ..., 3] -= 20
        other[..., 9:] += 10
        np.testing.assert_array_equal(x, I.displacement(self.history, other))
        for i in (0, 1):
            expected = self.paths[:, i, ..., 3+3*i]-self.history[:, i, -1, 3+3*i, None, None, None]
            np.testing.assert_array_equal(x[:, i, ..., 0], expected)

    def test_no_lookahead_and_rounded_precision(self):
        x = I.displacement(self.history, self.paths)
        cut = self.rng.normal(size=(8, 15))
        mask = np.broadcast_to(I.presence(self.order, 8)[:, :, None], x.shape[:-2])
        other = x.copy()
        other[~mask] += 123
        for sensor in I.SENSORS:
            before = I.panel(I.sensor_features(x, cut, sensor), mask)
            after = I.panel(I.sensor_features(other, cut, sensor), mask)
            np.testing.assert_array_equal(before, after)
        zero = np.zeros_like(x)
        np.testing.assert_array_equal(I.sensor_features(zero, cut, "rounded"),
                                      I.sensor_features(zero+.00049, cut, "rounded"))
        np.testing.assert_array_equal(I.sensor_features(zero, np.zeros_like(cut), "tokens"),
                                      np.full((*zero.shape[:-2], 1), 15))

    def test_sensor_matches_compact_bank(self):
        bank = dict(cal_traces=self.paths, cal_history=self.history, order=self.order,
                    success=np.zeros((4, 9, 16, 5), bool))
        x = I.displacement(self.history, self.paths)
        cut = np.quantile(x[..., -1, 0].reshape(-1, 8), np.arange(1, 16)/16, axis=0).T
        bins = I.sensor_features(x, cut, "tokens")[..., 0]
        for n in (8, 16):
            reference, stream, _ = I.P.inputs(bank, bank, n)
            np.testing.assert_array_equal(I.crossed(bins).reshape(-1, 16), reference)
            present = np.zeros_like(reference, dtype=bool)
            np.put_along_axis(present, stream//16, True, axis=1)
            np.testing.assert_array_equal(I.presence(self.order, n).reshape(4, 16).repeat(9, 0), present)

    def test_cross_and_replace_blocks(self):
        labels = np.arange(4*2*3*2).reshape(4, 2, 3, 2)
        p = I.crossed(labels)
        for i in range(9):
            np.testing.assert_array_equal(p[:, i, :2], labels[:, 0, i//3])
            np.testing.assert_array_equal(p[:, i, 2:], labels[:, 1, i%3])
        for key, columns in I.BLOCKS.items():
            x = np.full_like(p, -1)
            got = I.substitute(x, p, key)
            np.testing.assert_array_equal(got[..., columns], p[..., columns])
            self.assertEqual(np.sum(got == -1), p.size//2)
            self.assertTrue((x == -1).all())

    def test_fixture_and_marginal_access(self):
        class Echo:
            def predict(self, x):
                return np.tile(x[:, :4], (1, 20))

        rest = self.rng.normal(size=(4, 3))
        prior = self.rng.normal(size=(13, 4))
        truth = self.rng.normal(size=(4, 9, 4))
        for k in (*I.BLOCKS, None):
            got = I.marginal(Echo(), rest, prior, truth, k)
            expected = np.broadcast_to(prior.mean(0), truth.shape).copy()
            if k:
                expected[..., I.BLOCKS[k]] = truth[..., I.BLOCKS[k]]
            np.testing.assert_allclose(got[:, :, 0, :4], expected)
        h = np.zeros((1, 4, 9))
        h[:, -1, 3] = .095
        h[:, -1, 6] = .295
        q = np.log([[[.1, 2., .2, 2.]]])
        np.testing.assert_allclose(I.features(q, I.fixture(h))[0, 0, -3:], [.5, 1.25, .015])

    def test_missing_puck_uses_training_prior(self):
        class Fit:
            def predict(self, x):
                return np.ones((len(x), 2))

        x = np.zeros((4, 2, 3, 8, 1))
        mask = np.zeros((4, 2, 8), bool)
        mask[:, 0, 7] = True
        estimate = I.infer((Fit(), np.array([2., 3.])), x, mask)
        self.assertTrue((estimate[:, 0] == 1).all())
        self.assertTrue((estimate[:, 1] == [2., 3.]).all())


if __name__ == "__main__":
    unittest.main()
