"""Sparse calibration records include their own addresses and no hidden replay state."""
import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_thin as T


class TestThinning(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(637)
        self.paths = rng.uniform(-.2, .6, (3, 2, 3, 8, 26, 2))
        self.order = np.stack([rng.permutation(16)[:8] for _ in self.paths])

    def test_packed_sizes_and_reconstruction(self):
        for fmt, size, cap in (("f64", 776, 834), ("f32", 392, 418),
                               ("fine", 200, 210), ("rounded", 200, 210)):
            self.assertEqual(T.storage(fmt, False).itemsize*2, cap)
            for sparse in (True, False):
                blob = T.pack(self.paths, self.order, fmt, sparse)
                self.assertEqual(blob.shape, (27, size if sparse else 4*cap))
                self.assertEqual(blob.dtype, np.uint8)
                recovered, mask = T.unpack(np.frombuffer(blob.tobytes(), np.uint8).reshape(27, -1), fmt, sparse)
                self.assertTrue((mask.sum((1, 2)) == 8).all())
                self.assertFalse(recovered[~mask].any())
                for row in range(27):
                    i, j = divmod(row, 9)
                    for address in self.order[i]:
                        puck, speed = divmod(address, 8)
                        self.assertTrue(mask[row, puck, speed])
                        profile = j//3 if puck == 0 else j%3
                        trial = self.paths[i, puck, profile, speed]
                        expected = (np.r_[trial[2:10, 1], trial[[4, 9, 15, 25], 0]]
                                    if sparse else trial.ravel())
                        np.testing.assert_equal(recovered[row, puck, speed], T.decode(T.encode(expected, fmt), fmt))

    def test_no_access_to_unobserved_commands_or_ticks(self):
        other = self.paths.copy()
        other[..., :2, :] = 0.
        other[..., 10:, 1] = 5.
        for row, commands in enumerate(self.order):
            for j in set(range(16))-set(commands):
                other[row, j//8, :, j%8] = 7.
        np.testing.assert_equal(T.pack(self.paths, self.order, "f64"), T.pack(other, self.order, "f64"))

    def test_fixed_interpolation_exact_on_samples(self):
        sparse = T.samples(self.paths, True)
        extended = T.interpolate(sparse)
        np.testing.assert_equal(T.samples(extended, True), sparse)
        np.testing.assert_allclose(extended[..., 0, 0], sparse[..., 8]/5)
        np.testing.assert_allclose(extended[..., 25, 1], sparse[..., 7])
        np.testing.assert_equal(T.represent(sparse, "frozen"), T.represent(sparse, "interpolated"))

    def test_bad_buffers_and_overflow(self):
        buf = T.pack(self.paths, self.order, "rounded")
        for bad in (buf[:, :-1], buf.astype(float)):
            with self.assertRaises(ValueError):
                T.unpack(bad, "rounded")
        buf[0, 0] = buf[0, 25]
        with self.assertRaises(ValueError):
            T.unpack(buf, "rounded")
        with self.assertRaises(ValueError):
            T.encode(np.array([3.3]), "fine")
        with self.assertRaises(ValueError):
            T.encode(np.array([np.nan]), "f32")
        np.testing.assert_equal(T.encode(np.array([-.0015, -.0005, .0005, .0015]), "rounded"), [-2, 0, 0, 2])

    def test_one_puck_cannot_see_the_other(self):
        truth = np.log(np.arange(1, 37).reshape(3, 2, 3, 2))
        pairs = T.I.crossed(truth)
        np.testing.assert_equal(T.recover(pairs), truth)
        pairs[0, 2, 0] += 1.
        with self.assertRaises(AssertionError):
            T.recover(pairs)


if __name__ == "__main__":
    unittest.main()
