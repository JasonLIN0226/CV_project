"""Temporary complete local reports with known matched contrasts."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.aggregate_results import acquisition_crossover_local as L
from scripts.train_scorer import acquisition_crossover_local as fit

R, A, S = L.R, L.A, L.S


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


class ReportChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "runs" / S.LOCAL / "mps"
        data = self.root / "tensors"
        fake = patch.object(S, "DATA", data)
        fake.start()
        self.addCleanup(fake.stop)
        self.groups = [f"cog_validation_{i//3:03d}" for i in range(96)]
        self.draws = np.random.default_rng(65433).integers(0, 32, (100, 32))

    def build(self, version):
        base = S.DATA / R.X.T.SOURCE / version
        write(base / "groups.json", self.groups)
        torch.save(dict(q=torch.full((96,), 52)), base / "validation.pt")
        sha = A.sha(base / "validation.pt")
        original = self.root / "runs" / R.X.W.TRANSFER / version / "transfer_17.json"
        write(original, dict(fit=dict(origin={}, checkpoints={}), families=self.groups, validation_sha256=sha))
        path = S.DATA / "mps" / version / "reader_17"
        path.mkdir(parents=True)
        signature = dict(seed=17, variant=version, selector=A.SEEDS[17], gpu="mps", origin={}, frozen={})
        scores, logs = {}, {}
        for name in R.ARMS:
            file = path / (name+".pt")
            file.write_text(name)
            meta = dict(sha256=A.sha(file), updates=1350, seconds=1., actual_mac=100)
            if name.endswith("_B0"):
                meta.update(pool_sha256="same", label_sha256=name.split("_")[0])
            elif name != "cold_DP":
                src, dst, method = name.split("_")
                meta.update(initial_sha256=logs[src+"_B0"]["sha256"])
                if method == "CE":
                    meta.update(pool_sha256="same", label_sha256=dst, target_mac=100, pool_mac=1, dp_steps=1350)
            logs[name] = meta
            write(path / (name+".json"), dict(signature=signature, entry=meta))
            val = 1.25 if name == "terminal_mixed_CE" else 1.
            scores[name] = dict(terminal=[val]*96, early=[1.]*96, mixed=[(val+1)/2]*96,
                                stochastic=[1.]*96, kept=[[0, 1]]*96, factorized_changes=0)
        write(self.out / version / "crossover_17.json", dict(fit=dict(signature=signature, arms=logs),
              development=dict(input_sha256=sha), families=self.groups, scores=scores))
        return path

    def test_matching(self):
        data = {}
        for version in ("v5b", "v5c"):
            self.build(version)
            x = L.aggregate(self.out, "mps", [17], version, self.draws)
            self.assertTrue(x["transfer"])
            self.assertEqual(x["results"]["terminal"]["effects"]["interaction"]["hi"], -.25)
            self.assertEqual(x["results"]["mixed"]["effects"]["feedback_final"]["lo"], .125)
            data[version] = x
        result = dict(data=data, device="mps", seeds=[17])
        content = L.render(result, "summary.json")
        self.assertEqual(content.count("All three transfer criteria passed."), 2)
        self.assertNotIn("H200", content)
        json.dumps(result, allow_nan=False)

    def test_changed_weights(self):
        path = self.build("v5c")
        (path / "cold_DP.pt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed cold_DP checkpoint"):
            L.aggregate(self.out, "mps", [17], "v5c", self.draws)

    def test_bad_pairing(self):
        self.build("v5c")
        report = self.out / "v5c" / "crossover_17.json"
        x = L.read(report)
        x["families"].reverse()
        write(report, x)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            L.aggregate(self.out, "mps", [17], "v5c", self.draws)

    def test_hardware(self):
        self.build("v5b")
        report = self.out / "v5b" / "crossover_17.json"
        x = L.read(report)
        x["fit"]["signature"]["gpu"] = "cuda"
        write(report, x)
        with self.assertRaisesRegex(ValueError, "Changed hardware"):
            L.aggregate(self.out, "mps", [17], "v5b", self.draws)

    def test_paths(self):
        self.assertEqual(fit.OUT.parents[0], S.ROOT / "runs")
        self.assertEqual(fit.S.DATA, S.DATA)
        for name in ("observations/fake", "evaluation_only/fake", "observation_index.json", "cog_evaluation_fake"):
            with self.assertRaises(PermissionError):
                L.guard("open", [name])


if __name__ == "__main__":
    unittest.main(verbosity=2)
