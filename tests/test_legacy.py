"""Historical Gate and Synergy evidence, including the distinctions between scoring protocols."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from retention.environments.legacy import verify

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "legacy"


class LegacyTest(unittest.TestCase):
    def test_both_panels(self):
        result = verify(ROOT)
        json.dumps(result, allow_nan=False)
        gate, synergy = result["gate"], result["synergy"]
        self.assertEqual(len(gate["panel"]), 16)
        self.assertEqual(len(synergy["panel"]), 16)
        self.assertEqual(gate["panel"]["ours"], 94.53)
        self.assertEqual(gate["panel"]["c2r_slots"], 79.51)
        self.assertEqual(gate["policies"]["weaver_sparse"]["route_accuracy"], 622 / 1152)
        self.assertIsNone(gate["policies"]["pacc_full"]["cue_kept"])
        self.assertEqual(synergy["panel"]["ours"], 0.0036)
        self.assertEqual(synergy["panel"]["c2r_slots"], -0.0046)
        for model in synergy["models"].values():
            self.assertEqual(len(model), 19)
            self.assertEqual(len(model["deletion_cost_student_set"]["S"]["regret_by_fit"]), 3)
            self.assertEqual(len(model["fifo"]["S"]["regret_by_fit"]), 1)
            self.assertIsNone(model["pacc"]["S"]["needed_evidence_lost"])
            self.assertGreater(abs(model["appearance_only_student"]["S"]["reference_delta"]), 1e-5)

    def test_reject_changed_observations_even_after_rehash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ref = json.loads((ROOT / "reference.json").read_text())
            with np.load(ROOT / "episodes.npz") as f:
                x = {k: f[k] for k in f.files}
            for k in ("gate_routes", "synergy_regret"):
                values = x[k].copy()
                x[k].flat[0] = 1 - x[k].flat[0]
                np.savez_compressed(path / "episodes.npz", **x)
                ref["sha256"] = hashlib.sha256((path / "episodes.npz").read_bytes()).hexdigest()
                (path / "reference.json").write_text(json.dumps(ref))
                with self.assertRaises(ValueError):
                    verify(path)
                x[k] = values
