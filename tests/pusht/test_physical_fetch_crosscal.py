import itertools
import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_crosscal as P


def fake():
    rng = np.random.default_rng(623)
    return dict(seed=np.arange(16), dx=rng.uniform(.08, .75, (16, 6, 16)),
                success=rng.random((16, 6, 16, 5)) < .4)


class TransferTest(unittest.TestCase):
    def test_speeds_and_families(self):
        bank = fake()
        near_x, y, t = P.compose(bank, "near", False)
        wide_x, z, t2 = P.compose(bank, "wide", False)
        self.assertEqual(y.shape, (48, 16, 5))
        self.assertEqual(t.shape, (48, 8))
        self.assertEqual(t.dtype, np.uint8)
        np.testing.assert_array_equal(t >> 4, t2 >> 4)
        np.testing.assert_array_equal(y, z)
        np.testing.assert_array_equal(t & 15, np.take_along_axis(near_x, t >> 4, axis=1))
        np.testing.assert_array_equal(np.sort(t >> 5), np.tile(np.arange(8), (48, 1)))
        for i in range(2):
            for j in range(8):
                decoded = y[24*i:24*i+24, 2*j:2*j+2]
                expected = bank["success"][8*i+j][:, P.RELEASE]
                np.testing.assert_allclose(decoded.reshape(4, 6, 2, 5).mean(1), np.tile(expected.mean(0), (4,1,1)))
        bank["dx"][:, :, P.RELEASE] += 1.
        bank["success"][:, :, P.CALIBRATION["near"]] = False
        shifted = P.compose(bank, "near", False)
        for a, b in zip((near_x, y, t), shifted):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.all(near_x == wide_x))

    def test_transfer_likelihood(self):
        bank = fake()
        model = P.Independent(bank, "near")
        obs = np.array([[2*2*16+3, (7*2+1)*16+9]], np.uint8)
        pred = model.predict(obs)[0]
        targets = bank["success"].reshape(-1,16,5)[:,P.RELEASE]
        for station, speed, value in ((2, 8, 3), (7, 10, 9)):
            bins = P.C.F.bins(bank).reshape(-1,16)[:,speed]
            weights = np.exp(-1.3*(bins-value)**2)
            expected = np.average(targets, axis=0, weights=weights)
            np.testing.assert_allclose(pred[2*station:2*station+2], expected)
        np.testing.assert_allclose(pred[:2], targets.mean(0))
        with self.assertRaises(ValueError):
            model.predict(np.repeat(obs, 2, axis=1))

    def test_independent_backups_match_enumeration(self):
        model = P.Independent(fake(), "near")
        model.freq[:] = 0.
        model.freq[[3, 18, 27]] = [.3, .2, .5]

        def value(pair, future, goal):
            if future == 0:
                top = np.vstack([model.prior, *model.lut[list(pair)]]).max(0)
                return top.mean() if goal is None else top[goal]
            total = 0.
            for i in np.flatnonzero(model.freq):
                total += model.freq[i]*max(value(p, future-1, goal)
                                            for p in itertools.combinations((*pair, i), 2))
            return total

        for known in (True, False):
            table = P.backups(model, 2, known)
            for g in range(5 if known else 1):
                self.assertAlmostEqual(table[2][6, 13, g], value((6, 13), 2, g if known else None))

    def test_two_byte_references(self):
        bank = fake()
        model = P.Independent(bank, "near")
        _, _, stream = P.compose(bank, "near", False)
        choice, mem = P.finite(model, stream)
        self.assertEqual(mem.nbytes, 2*len(stream))
        self.assertTrue((mem[:, :, None] == stream[:, None]).any(2).all())
        np.testing.assert_array_equal(model.predict(mem).argmax(1), choice)
        for i in [1, 14]:
            alone, alone_mem = P.finite(model, stream[i:i+1])
            np.testing.assert_array_equal(alone[0], choice[i])
            np.testing.assert_array_equal(alone_mem[0], mem[i])
        early, kept = P.finite(model, stream, True)
        self.assertEqual(early.shape, choice.shape)
        self.assertEqual(kept.shape, (len(mem)*5, 2))
        np.testing.assert_array_equal(early, model.predict(kept).argmax(1)[np.arange(len(kept)),
                                                                          np.arange(len(kept))%5].reshape(-1, 5))

    def test_four_code_state(self):
        bank = fake()
        model = P.Independent(bank, "near")
        _, _, stream = P.compose(bank, "near", False)
        result = P.four_codes(model, stream, 17)
        self.assertEqual(result["state"].nbytes, 2*len(stream))
        by_station = np.take_along_axis(stream, (stream >> 5).argsort(1), axis=1)
        codes = np.asarray(result["code"])[by_station & 31]
        packed = (codes*(1 << (2*np.arange(8)))).sum(1)
        np.testing.assert_array_equal(packed, result["state"])
        tables = np.asarray(result["table"])[codes].reshape(len(stream), 16, 5)
        np.testing.assert_array_equal(result["decisions"], tables.argmax(1))


if __name__ == "__main__":
    unittest.main()
