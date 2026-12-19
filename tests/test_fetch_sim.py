"""Opt-in simulator parity checks for a training setup and an independent holdout."""
import os
from pathlib import Path
import unittest

from retention.environments import fetch_sim


ROOT = Path(__file__).resolve().parents[1] / "evidence" / "fetch"


@unittest.skipUnless(os.environ.get("FETCH_SIM_TESTS") == "1", "set FETCH_SIM_TESTS=1 for MuJoCo")
class SimulatorTest(unittest.TestCase):
    def test_physical_replay(self):
        for split, seed, orders, commands in (("train", 72500, 48, 0), ("critic", 82800, 128, 7296)):
            with self.subTest(split=split):
                result = fetch_sim.replay(ROOT, split, [0])
                self.assertEqual(result, dict(split=split, seeds=[seed], probes=32, launches=256,
                                              inventories=orders, outcomes=orders * 64, commands=commands))
