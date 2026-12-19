import json
from pathlib import Path
import tempfile
import unittest

from retention.environments import pusht


ROOT = Path(__file__).resolve().parents[1] / "evidence" / "pusht"


class PushTTest(unittest.TestCase):
    def test_paired_feedback_and_baselines(self):
        scores = pusht.verify(ROOT)
        json.dumps(scores, allow_nan=False)
        self.assertEqual(set(scores), {"v5b", "v5c"})
        for version, data in scores.items():
            with self.subTest(variant=version):
                self.assertEqual(len(data["baselines"]), 28)
                self.assertLess(data["feedback"]["paired"]["early"][2], 0)
                self.assertGreater(data["feedback"]["paired"]["final"][1], 0)
                self.assertEqual(data["feedback"]["dp_dense"]["marker_hit"], 0)
                diff, lo, hi = data["mixed_start"]["paired"]["mixed"]
                self.assertLess(lo, 0)
                self.assertGreater(hi, 0)
                self.assertAlmostEqual(diff, 0.0004253423 if version == "v5b" else -0.0009801627)
        self.assertAlmostEqual(scores["v5c"]["baselines"]["pafu_kv_aux"][1], 0.45872805604)
        self.assertAlmostEqual(scores["v5c"]["pafu_minus_deletion_h12"][2], 0.000275061789)

    def test_independent_recalculation(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            changed = json.loads((ROOT / "reference.json").read_text())
            changed["expected"]["v5c"]["mixed_start"]["mixed"]["exact"] = 0.
            (target / "reference.json").write_text(json.dumps(changed))
            (target / "episodes.npz").write_bytes((ROOT / "episodes.npz").read_bytes())
            with self.assertRaisesRegex(ValueError, "mixed_start.mixed.exact"):
                pusht.verify(target)
