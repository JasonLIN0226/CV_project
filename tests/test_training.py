import ast
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from retention.__main__ import main
from retention.methods.neural import greedy
from retention.persistence import load

ROOT = Path(__file__).resolve().parents[1]


class PortableTrainingTests(unittest.TestCase):
    def test_no_environment_imports_or_presets(self):
        src = ROOT / "src/retention"
        files = [src / "training.py", src / "persistence.py"]
        for package in ("methods", "baselines"):
            files.extend((src / package).rglob("*.py"))
        for path in files:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn("environments", (node.module or "").split("."))
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("environments", alias.name.split("."))
        for config in (ROOT / "configs").glob("*.json"):
            self.assertNotRegex(config.read_text().lower(), r"pusht|fetch|motion|synergy|gate")

    def test_arrays_cli_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            for name, count in (("train", 10), ("eval", 7)):
                np.savez(root / (name + ".npz"),
                         features=rng.normal(size=(count, 5, 3)).astype("float32"),
                         symbols=rng.integers(0, 4, size=(count, 5)), alphabet_size=4,
                         cost_mse=rng.random((count, 5, 5)), cost_imitation=rng.random((count, 5, 5)))
            config = dict(seeds=[3], optimizer=dict(width=6), starts=["cold"],
                          epochs=1, arms={"risk": dict(mode="exact", objective="mse")})
            path = root / "neural.json"
            path.write_text(json.dumps(config))
            for method, cfg in [("neural", path), ("values", ROOT/"configs/prediction.json")]:
                args = ["retention", "train", method, "--config", str(cfg),
                        "--train", str(root/"train.npz"), "--evaluate", str(root/"eval.npz"),
                        "--save", str(root/method)]
                output = io.StringIO()
                with patch("sys.argv", args), redirect_stdout(output):
                    main()
                scores = json.loads(output.getvalue())
                self.assertTrue(scores)
                with np.load(root/"eval.npz") as data:
                    for name, metrics in scores.items():
                        model = load(root/method/(name+".npz"))
                        if method == "values":
                            ids = model.select(data["symbols"])
                        else:
                            ids = greedy(model, data["features"]).numpy()
                        self.assertAlmostEqual(metrics["mse"], data["cost_mse"][np.arange(7), *ids.T].mean())
