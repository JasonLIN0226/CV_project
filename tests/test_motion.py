import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from retention.environments import motion
from retention.environments._replay import paired


ROOT = Path(__file__).resolve().parents[1] / "evidence" / "motion"


class MotionTest(unittest.TestCase):
    def test_scene_pairs(self):
        report = motion.verify(ROOT)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["forecasts_per_seed"], 21098)
        self.assertAlmostEqual(report["matched"]["real"]["mse"], 0.006518247009251975)
        self.assertAlmostEqual(report["matched"]["real"]["cue_rate"], 2953 / 3072)
        self.assertGreater(report["paired"]["pafu_fresh_minus_real"][1], 0)
        self.assertGreater(report["paired"]["per_step_minus_final_final_query"][1], 0)
        self.assertLess(report["paired"]["imitation_minus_real"][1], 0)
        self.assertGreater(report["paired"]["imitation_minus_real"][2], 0)

    def test_resample_scene_families(self):
        x = np.array([5., 19., -1., -15.])
        actual = paired({"x": x}, [1, 2, 1, 2], seed=3, draws=50)
        np.testing.assert_allclose(actual["x"], [2., 2., 2.])
        with self.assertRaises(ValueError):
            paired({"x": x}, [1, 1, 1, 2], seed=3, draws=50)

    def test_bad_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            (target / "reference.json").write_bytes((ROOT / "reference.json").read_bytes())
            (target / "episodes.npz").write_bytes(b"invalid data")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                motion.verify(target)
