"""CPU-only synthetic receipts for the MPS cold mixed target comparison."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.aggregate_results import acquisition_learned_mac as R

T, S, X, A = R.T, R.S, R.X, R.A


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return A.sha(path)


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for module, key, path in ((T, "OUT", root / "runs" / T.NAME), (T, "CACHE", root / "build" / T.NAME),
                                  (S, "DATA", root / "build" / S.LOCAL)):
            mock = patch.object(module, key, path)
            mock.start()
            self.addCleanup(mock.stop)
        self.protocol = write(T.OUT / "protocol.md", "locked")
        self.groups = [f"cog_validation_{i % 32:03d}" for i in range(96)]
        self.path = T.OUT / "v5c" / "targets_29.json"

    def fixture(self, version="v5c", seeds=(29,), sign=-1):
        base = S.DATA / X.T.SOURCE / version
        write(base / "groups.json", self.groups)
        basis = write(base / "bases.pt", 128)
        write(base / "train.pt", 2880)
        torch.save(dict(q=torch.full((96,), 45)), base / "validation.pt")
        old = T.OUT.parent / S.BASE / version
        clocks = {}
        for split, count in (("train", 2880), ("validation", 96)):
            filename = f"{split}_clocks"
            sha = write(S.DATA / S.BASE / version / f"{filename}.pt", count)
            clocks[split] = dict(version=version, count=count, split=split, basis_sha256=basis,
                                 sha256=sha, input_sha256=A.sha(base / f"{split}.pt"), queries=40*count)
            write(old / f"{filename}.json", clocks[split])
        for index, seed in enumerate(seeds):
            actor, folder = A.SEEDS[seed], T.CACHE / version / f"reader_{seed}"
            initial, params, order = R.initialization(actor)
            sig = dict(variant=version, seed=seed, selector=actor, gpu="mps", torch=str(torch.__version__),
                       protocol=self.protocol, train=clocks["train"], code=R.sources())
            for key, study, names in (("origin", X.T.SOURCE, ("reader.pt", "selector.pt", "terminal.pt")),
                                      ("frozen", X.W.TRANSFER + "_retry1", ("selector.pt", "terminal.pt"))):
                location = S.DATA / study / version / f"reader_{seed}"
                sig[key] = {name: write(location / name, [seed, key, name]) for name in names}
            obs = dict(queries=40*2880, pairs=12345678)
            imit = dict(pairs=obs["pairs"], full_reference_calls=obs["queries"], pair_checks=obs["queries"],
                        extra_pair_checks=60, worst_decoded=1e-6)
            common = dict(development=clocks["validation"], families=self.groups,
                          validation_tables=dict(queries=40*96, pairs=123456))
            archive = dict(signature=dict(sig, gpu="NVIDIA H200", torch="cluster"), training_tables=obs)
            write(old / f"crossover_{seed}.json", dict(**common, fit=archive, scores={"unrelated": 999}))
            entries, scores, parity = {}, {}, {}
            for arm in T.ARMS:
                sha = write(folder / f"{arm}.pt", [seed, arm])
                entries[arm] = dict(initial_sha256=initial, parameters=params, updates=1350, sha256=sha,
                                    seconds=10, mse=[1.]*30)
                write(folder / f"{arm}.json", dict(signature=sig, entry=entries[arm]))
                parity[arm] = dict(rows=[0, 1439, 2879], gradient=1e-7, loss=1e-7)
                terminal = np.full(96, 2.)
                if arm == R.OBS:
                    terminal += sign * (1 + index + np.arange(96) % 32) / 100
                scores[arm] = dict(terminal=terminal.tolist(), early=[1.]*96, mixed=((terminal + 1)/2).tolist(),
                                   stochastic=[3.]*96, kept=[[0, 1]]*96, factorized_changes=0)
            fit = dict(signature=sig, arms=entries, observed=obs, imitation=imit, parity=parity, order_sha256=order)
            write(T.OUT / version / f"targets_{seed}.json", dict(**common, fit=fit, scores=scores))

    def test_draws_and_coverage(self):
        self.fixture(seeds=R.ORDER)
        for coverage in (1, 2, 3):
            report = R.aggregate("v5c", R.ORDER[:coverage])
            result = report["data"]["contrasts"]["mixed"][R.OBS][R.IMIT]
            expected = -(1 + np.arange(coverage)[:, None] + np.arange(32)[None, :]) / 200
            draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
            samples = expected.mean(0)[draws].mean(1)
            np.testing.assert_allclose([result["lo"], result["hi"]], np.percentile(samples, [2.5, 97.5]))
            np.testing.assert_allclose(result["seed_diff"], expected.mean(1))
            self.assertEqual(report["primary"], "favors observed futures" if coverage == 3 else None)
            self.assertEqual(report["data"]["means"]["stochastic"][R.OBS], 3)
            text = R.render(report, "summary.json")
            self.assertIn(f"{coverage} of 3 seed pairs", text)
            self.assertIn("| 29 | 127 | Greedy mixed |", text)
            self.assertNotIn("H200", text)
            json.dumps(report, allow_nan=False)

    def test_secondary_and_primary_decisions(self):
        for version, sign, verdict in (("v5b", 1, None), ("v5c", 1, "favors imitation"),
                                       ("v5c", 0, "is inconclusive")):
            self.fixture(version, R.ORDER, sign)
            self.assertEqual(R.aggregate(version, R.ORDER)["primary"], verdict)

    def test_partial_and_duplicate_reports(self):
        self.fixture()
        for seeds in ([], [43], [29, 17], [29, 29]):
            with self.assertRaisesRegex(ValueError, "seed order"):
                R.aggregate("v5c", seeds)
        with self.assertRaises(FileNotFoundError):
            R.report("v5c", [29, 43])
        self.assertFalse((T.OUT / "summary_v5c_2.json").exists())
        R.report("v5c", [29])
        self.assertIn("Interim", (T.OUT / "results_v5c_1.md").read_text())
        with self.assertRaises(FileExistsError):
            R.report("v5c", [29])

    def test_mismatch_rejections(self):
        self.fixture()
        original = self.path.read_text()
        cases = [
            (("fit", "signature", "gpu"), "NVIDIA H200", "hardware"),
            (("fit", "signature", "code"), {}, "software"),
            (("fit", "signature", "protocol"), "changed", "protocol"),
            (("fit", "signature", "frozen"), {}, "frozen"),
            (("fit", "signature", "selector"), 113, "seeds"),
            (("development", "count"), 95, "splits"),
            (("families",), self.groups[::-1], "family order"),
            (("fit", "imitation", "full_reference_calls"), 4, "imitation"),
            (("fit", "observed", "pairs"), 4, "prediction tables"),
            (("fit", "arms", R.IMIT, "initial_sha256"), "changed", "initialization"),
            (("fit", "arms", R.OBS, "updates"), 1349, "schedule"),
            (("fit", "order_sha256"), "changed", "minibatch"),
            (("fit", "parity", R.OBS, "rows"), [], "parity"),
            (("scores", R.IMIT, "mixed"), [4.]*96, "weights"),
            (("scores", R.OBS, "early"), [float("nan")]*96, "MSE"),
            (("scores", R.OBS, "kept"), [[1, 42]]*96, "memory"),
            (("scores",), {}, "cold arms"),
        ]
        for keys, wrong, reason in cases:
            with self.subTest(keys=keys):
                obj = target = json.loads(original)
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = wrong
                write(self.path, obj)
                with self.assertRaisesRegex(ValueError, reason):
                    R.aggregate("v5c", [29])

    def test_asset_change(self):
        self.fixture()
        cache = T.CACHE / "v5c" / "reader_29"
        for path, reason in ((cache / f"{R.OBS}.pt", "checkpoint"), (cache / f"{R.IMIT}.json", "receipt"),
                             (S.DATA / X.T.SOURCE / "v5c" / "reader_29" / "reader.pt", "world model"),
                             (S.DATA / S.BASE / "v5c" / "train_clocks.pt", "clock targets")):
            with self.subTest(path=path):
                original = path.read_bytes()
                write(path, "changed")
                with self.assertRaisesRegex(ValueError, reason):
                    R.aggregate("v5c", [29])
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
