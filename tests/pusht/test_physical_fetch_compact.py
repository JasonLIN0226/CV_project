"""Check simultaneous trial identities, causal input interfaces, and paired grouping."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.aggregate_results import physical_fetch_compact as P


class TestCompact(unittest.TestCase):
    def bank(self):
        rng = np.random.default_rng(711)
        shape = (8, 6, 16)
        return dict(seed=np.arange(8), dx=rng.uniform(.05, .65, shape),
                    violation=rng.random(shape) < .1, success=rng.random((*shape, 5)) < .5)

    def test_nested_calibration_streams(self):
        bank = self.bank()
        x, y, bins = P.compose(bank, "offset_16", True)
        for t in [8, 12]:
            sub, outcomes, b = P.compose(bank, f"offset_{t}", True)
            np.testing.assert_array_equal(x[:, :t], sub)
            np.testing.assert_array_equal(y, outcomes)
            np.testing.assert_array_equal(bins, b)
        for key in ("double_8", "stations_2"):
            sub, _, b = P.compose(bank, key, True)
            np.testing.assert_array_equal(sub, x[:, :8])
            np.testing.assert_array_equal(bins, b)
        with self.assertRaises(ValueError):
            P.compose(bank, "unexpected", True)

    def test_compound_outcome_indices(self):
        bank = self.bank()
        dist = np.arange(16)*.02
        bank["dx"][:] = dist
        bank["violation"][:] = False
        bank["violation"][:, :, 6] = True
        bank["success"][:] = np.arange(16)[:, None]%5 == np.arange(5)
        for name in ("offset_8", "double_8"):
            x, y, bins = P.compose(bank, name, False)
            self.assertEqual(y.shape, (96, 16, 5))
            np.testing.assert_array_equal(bins[0], np.tile(np.floor(dist[P.S.MENUS[2]]/.05).astype(int), 2))
            for a, i in enumerate(P.T.SPEED):
                for b, j in enumerate(P.T.SPEED):
                    if name == "offset_8":
                        expected = (abs((dist[i]-dist[j])*1000-P.T.GOAL)<50) & (i!=6) & (j!=6)
                    else:
                        expected = (i%5==np.arange(5)) & (j%5==np.arange(5))
                    np.testing.assert_array_equal(y[:, a*4+b], np.tile(expected, (len(x), 1)))

    def test_future_success_does_not_enter_writes(self):
        data = {"train":self.bank(), "dev":self.bank()}
        data["dev"]["seed"] += 8
        tr, y, bins, dev, _, _ = P.streams(data, "double_8")
        data["dev"]["success"][:] = False
        tr2, y2, b2, dev2, actual, _ = P.streams(data, "double_8")
        self.assertFalse(actual.any())
        for a,b in zip((tr, y, bins, dev), (tr2, y2, b2, dev2)):
            np.testing.assert_array_equal(a,b)
        with patch.object(P.B, "fit", side_effect=RuntimeError("stop before inference")) as fit:
            with self.assertRaisesRegex(RuntimeError, "stop before inference"):
                P.fit("belief",tr,y,bins,dev)
            args = fit.call_args.args
            self.assertIs(args[0],bins)
            self.assertIs(args[1],y)
            self.assertIs(args[2],dev)

    def test_score_grouping_and_reject_invalid_actions(self):
        y = np.zeros((48,16,5), bool)
        y[::2,0,:] = True
        y[24:,0,:2] = True
        ids = np.zeros((48,5),int)
        np.testing.assert_allclose(P.rate(y,ids), [.5,.7])
        for invalid in (ids.astype(float),ids[:,1:],ids+16,ids-1):
            with self.assertRaises(ValueError):
                P.rate(y,invalid)

    def test_models_must_return_two_bytes_and_consistent_actions(self):
        x,y,bins = P.compose(self.bank(), "stations_8", True)
        raw = P.F.fit(bins,y,x)
        P.pack(raw,*x.shape)
        with self.assertRaises(ValueError):
            P.pack(dict(raw, state=raw["state"].astype(np.int64)), *x.shape)
        with self.assertRaises(AssertionError):
            P.pack(dict(raw, decisions=(raw["decisions"]+1)%16), *x.shape)


if __name__=="__main__":
    unittest.main()
