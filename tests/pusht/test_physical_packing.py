"""Synthetic checks for the station-boundary compression experiment."""
import itertools
import unittest

import numpy as np

from scripts.evaluate import physical_packing as p


class PackingTests(unittest.TestCase):
    def test_exact_packed_layout_and_invalid_inputs(self):
        codes = np.stack([np.roll(np.arange(16, dtype=np.uint8)%8, i) for i in range(8)])
        raw = p.pack3(codes)
        self.assertEqual(raw.shape, (8, 6))
        self.assertEqual(raw.nbytes, 48)
        np.testing.assert_array_equal(p.unpack3(raw), codes)
        for row, buf in zip(codes, raw):
            self.assertEqual(int.from_bytes(buf.tobytes(), "big"), int("".join(f"{x:03b}" for x in row), 2))
        for x in (codes[:, :15], codes.astype(float), codes+1):
            with self.assertRaises(ValueError):
                p.pack3(x)
        for x in (raw[:, :5], raw.astype(np.int64)):
            with self.assertRaises(ValueError):
                p.unpack3(x)

    def test_incremental_rounding_and_common_commit(self):
        x = np.full((8, 10, 16), .04)
        x[:, :, :3] = 0.
        x[:, 0, 1] = -2.
        x[:, 0, 2] = 2.
        lo, hi = np.zeros(16), np.ones(16)
        hi[0] = 0
        packed, decoded, books = p.responses(x, lo, hi)
        self.assertEqual(books["three_bit"]["parameter_bytes"], 256)
        self.assertEqual(books["eight_bit"]["parameter_bytes"], 256)
        for k in (p.COMMIT, p.STREAM):
            self.assertEqual(packed[k].nbytes, 48)
            np.testing.assert_array_equal(decoded[k][:, :3], np.tile([0., 0., 1.], (8, 1)))
        np.testing.assert_array_equal(p.unpack3(packed[p.STREAM])[:, 3:], 0)
        np.testing.assert_array_equal(p.unpack3(packed[p.COMMIT])[:, 3:], 3)
        for y in (x[:1], np.pad(x, ((0, 0), (0, 3), (0, 0)))):
            other, _, calibration = p.responses(y, lo, hi)
            self.assertEqual(calibration, books)
            for k in (p.COMMIT, p.STREAM):
                np.testing.assert_array_equal(other[k], packed[k][:len(y)])
        with self.assertRaises(ValueError):
            p.responses(x*np.nan, lo, hi)

    def test_no_recent_data_during_writes(self):
        rng = np.random.default_rng(512)
        row = dict(observed=rng.normal(size=(59, 3)), commands=rng.normal(size=(58, 2)))
        before = p.e4.increments(row)
        for array in row.values():
            array[-4:] += 10
        np.testing.assert_array_equal(before, p.e4.increments(row))

    def test_expected_best_two_against_explicit_products(self):
        rng = np.random.default_rng(34)
        for stations, siblings in ((2, 6), (4, 3), (8, 2)):
            gains = rng.integers(0, 6, size=(2, stations, siblings, 3))
            gains[0, :, :, 0] = 5
            gains[1, :, :, 0] = 0
            brute = []
            for indices in itertools.product(range(siblings), repeat=stations):
                values = gains[:, np.arange(stations), indices, :]
                brute.append(np.sort(values, axis=1)[:, -2:].sum(axis=1))
            np.testing.assert_array_equal(p.top_two(gains), np.mean(brute, axis=0))
        with self.assertRaises(ValueError):
            p.top_two(gains+1)

    def test_two_address_bound_and_strict_margin(self):
        z = np.zeros((192, 5, 3))
        control = np.ones_like(z)
        control[:48] = 0.
        scores = dict(full=np.ones_like(z), recent=z, byte8=control, nibble16=control)
        scores.update({p.COMMIT: control, p.STREAM: z})
        out = p.report(scores, np.ones((192, 5)), control)
        self.assertEqual(out["two_address_upper"]["interval"], [.25]*3)
        self.assertEqual(out["controls"][p.COMMIT]["peak_bytes"], 64)
        self.assertEqual(out["controls"][p.STREAM]["peak_bytes"], 48)
        self.assertEqual(out["boundary_minus_each_step"]["by_group"], [0., 1., 1., 1.])
        self.assertEqual(out["boundary_minus_each_step"], out["action_disagreement"])
        self.assertFalse(out["excludes_margin"])
        scores[p.COMMIT] = np.ones_like(z)
        scores[p.COMMIT].ravel()[:288] = 0.
        self.assertFalse(p.report(scores, np.ones((192, 5)), control)["excludes_margin"])
        scores[p.COMMIT].ravel()[0] = 1.
        self.assertTrue(p.report(scores, np.ones((192, 5)), control)["excludes_margin"])
        with self.assertRaises(ValueError):
            p.report(scores, np.zeros((192, 5)), control)


if __name__ == "__main__":
    unittest.main(verbosity=2)
