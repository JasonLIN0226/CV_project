"""Synthetic, CPU-only end-to-end checks for exact versus sampled PushT reports."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sampled as S
from scripts.train_scorer import acquisition_sampled as estimator

A, X, R = S.A, S.X, S.R


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))
    return A.sha(path)


def sources(driver):
    paths = [R.L.__file__, driver.__file__, *driver.sources()]
    return {str(Path(p).resolve().relative_to(S.ROOT)): A.sha(Path(p)) for p in paths}


class PairedReport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "runs" / "sampled_study"
        self.args = SimpleNamespace(work=self.root / "reproduction", out=self.out, seeds=3)
        self.groups = [f"cog_validation_{i % 32:03d}" for i in range(96)]
        self.receipt = self.out / "v5c" / "sampled_17.json"
        self.ref = self.out.parent / S.PANEL
        self.cross = self.out.parent / R.L.CROSS
        self.sampled = S.PAIRS["cold"][1]
        self.dest = self.args.work / self.out.name / "v5c" / "reader_17" / "sampled"

    def inputs(self, v):
        base = self.args.work / X.T.SOURCE / v
        write(base / "groups.json", self.groups)
        basis = write(base / "bases.pt", [v, 128])
        write(base / "train.pt", 2880)
        torch.save(dict(q=torch.full((96,), X.F.FIRST + 39)), base / "validation.pt")
        clocks = {}
        for split, count in (("train", 2880), ("validation", 96)):
            path = self.args.work / R.L.CROSS / v / f"{split}_clocks.pt"
            clocks[split] = dict(version=v, split=split, count=count, queries=40*count,
                                 sha256=write(path, [v, count]), input_sha256=A.sha(base / f"{split}.pt"),
                                 basis_sha256=basis)
            write(self.cross / v / f"{split}_clocks.json", clocks[split])
        return clocks

    def fixture(self, seeds=(17,), versions=("v5c",), sign=-1):
        for v in versions:
            clocks = self.inputs(v)
            for seed in seeds:
                suffix = Path(v) / f"reader_{seed}"
                actor = A.SEEDS[seed]
                initial, params, order = S.initialization(actor)
                obs = dict(queries=40*2880, pairs=123456, seconds=2.)
                common = dict(families=self.groups, development=clocks["validation"],
                              validation_tables=dict(queries=40*96, pairs=1234, seconds=.1))
                sig = dict(seed=seed, selector=actor, variant=v, gpu="NVIDIA H200", torch="cluster",
                           train=clocks["train"])
                for key, study, names in (("origin", X.T.SOURCE, ("reader.pt", "selector.pt", "terminal.pt")),
                                          ("frozen", X.W.TRANSFER+"_retry1", ("selector.pt", "terminal.pt"))):
                    folder = self.args.work / study / suffix
                    sig[key] = {k: write(folder / k, [key, k, seed]) for k in names}

                def score(delta=0.):
                    final = np.full(96, 2.) + delta
                    return dict(kept=[[0, 1]]*96, terminal=final.tolist(), early=[1.]*96,
                                mixed=((final+1.)/2).tolist(), stochastic=[2.5]*96)

                def entry(folder, arm, start):
                    return dict(initial_sha256=start, seconds=1., updates=1350, mse=[2.]*30, parameters=params,
                                sha256=write(folder / f"{arm}.pt", [seed, v, arm]), actual_mac=5000)

                old = self.args.work / R.L.CROSS / suffix
                logs = {name: entry(old, name, initial) for name in R.H.ARMS}
                for start in R.H.STARTS:
                    logs[start+"_B0"].update(pool_sha256=start, label_sha256=start)
                for a, b in R.H.CELLS:
                    for kind in ("CE", "DP"):
                        logs[f"{a}_{b}_{kind}"]["initial_sha256"] = logs[a+"_B0"]["sha256"]
                    logs[f"{a}_{b}_CE"].update(pool_sha256=a, label_sha256=b, target_mac=5000,
                                               pool_mac=100, dp_steps=1350)
                fit = dict(signature=sig, arms=logs, training_tables=obs)
                checksum = write(old / "fit.json", fit)
                write(self.cross / v / f"crossover_{seed}.json",
                      dict(**common, fit=fit, scores={name: score() for name in logs}))
                for name, out, driver in (("targets", self.ref, R.T), ("sampled", self.out, estimator)):
                    folder = self.args.work / out.name / suffix / name
                    signature = dict(version=v, seed=seed, selector=actor, arm=name, torch=sig["torch"],
                                     device=sig["gpu"], world=sig["origin"], code=sources(driver),
                                     crossover=checksum, protocol=write(out / "protocol.md", name),
                                     train=clocks["train"]["input_sha256"], basis=clocks["train"]["basis_sha256"])
                    arms, rows = {}, {}
                    for key in driver.ARMS:
                        start = key.split("_")[0]
                        sha = initial if start == "cold" else logs[start+"_B0"]["sha256"]
                        arms[key] = entry(folder, key, sha)
                        if name == "sampled":
                            arms[key].update(paths=16, sampled_paths=1350*64*16, uniform_seed=actor+51000,
                                             capture_max_error=1e-8)
                        delta = (seed + np.arange(96) % 32) * sign / 1000 if key == R.COLD else 0
                        rows[key] = score(delta)
                    receipt = dict(signature=signature, order_sha256=order, arms=arms, observed=obs)
                    if name == "targets":
                        receipt["imitation"] = dict(pairs=obs["pairs"], full_reference_calls=obs["queries"])
                    else:
                        receipt["gradient_max_difference"] = 1e-16
                    write(folder / "fit.json", receipt)
                    write(out / v / f"{name}_{seed}.json", dict(**common, fit=receipt, scores=rows))

    def test_paired_family_intervals_and_coverage(self):
        self.fixture((43, 17, 29), ("v5b", "v5c"))
        for size in (1, 2, 3):
            self.args.seeds = size
            report = S.aggregate(self.args)
            row = report["data"]["v5c"]["results"]["cold"]["mixed"]
            expected = -(np.array([17, 29, 43])[:size, None] + np.arange(32)[None, :]) / 2000
            draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
            lo, hi = np.percentile(expected.mean(0)[draws].mean(1), [2.5, 97.5])
            actual = row["contrast"]
            np.testing.assert_allclose([actual["lo"], actual["hi"]], [lo, hi])
            np.testing.assert_allclose(actual["seed_diff"], expected.mean(1))
            warm = report["data"]["v5c"]["results"]["terminal"]
            self.assertEqual(warm["mixed"]["contrast"]["diff"], 0.)
            self.assertEqual(warm["stochastic"]["exact"], 2.5)
            self.assertEqual(report["primary"], "favors exact DP" if size == 3 else None)
            text = S.render(report, "test.json")
            self.assertIn(f"{size} of 3 seed pairs", text)
            self.assertIn("| 17 | 113 | Random |", text)
            json.dumps(report, allow_nan=False)

    def test_direction_and_preservation(self):
        for sign, expected in ((0, "is inconclusive"), (1, "favors sampled gradients")):
            self.fixture(A.SEEDS, ("v5c", "v5b"), sign)
            self.assertEqual(S.aggregate(self.args)["primary"], expected)
        for count, suffix in ((1, "_interim_1"), (3, "")):
            self.args.seeds = count
            S.report(self.args)
            self.assertTrue((self.out / f"summary{suffix}.json").is_file())
            self.assertTrue((self.out / f"results{suffix}.md").is_file())
            with self.assertRaises(FileExistsError):
                S.report(self.args)

    def test_fail_closed_on_mismatches(self):
        self.fixture()
        inputs = S.inputs(self.args, "v5c")
        def load():
            return S.load(self.args, "v5c", 17, inputs[0], inputs[2], inputs[3])
        load()
        original = self.receipt.read_text()
        changes = [
            (("fit", "signature", "selector"), 149, "seed pair"),
            (("fit", "signature", "code"), {}, "training sources"),
            (("fit", "signature", "protocol"), "wrong", "protocol"),
            (("fit", "signature", "device"), "mps", "environment"),
            (("fit", "order_sha256"), "wrong", "order"),
            (("families",), self.groups[::-1], "family order"),
            (("development", "count"), 95, "family order"),
            (("validation_tables", "pairs"), 11, "prediction tables"),
            (("fit", "observed", "queries"), 11, "prediction tables"),
            (("fit", "arms", self.sampled, "updates"), 1300, "budget"),
            (("fit", "arms", self.sampled, "actual_mac"), 0, "budget"),
            (("fit", "arms", self.sampled, "paths"), 2, "estimator"),
            (("fit", "arms", self.sampled, "uniform_seed"), 0, "estimator"),
            (("fit", "arms", self.sampled, "initial_sha256"), "wrong", "initialization"),
            (("fit", "arms", S.PAIRS["terminal"][1], "initial_sha256"), "wrong", "initialization"),
            (("scores", self.sampled, "mixed"), [5.]*96, "weights"),
            (("scores", self.sampled, "kept"), [[1, 42]]*96, "memory"),
            (("scores", self.sampled, "early"), [float("nan")]*96, "MSE"),
            (("scores",), {}, "Incomplete sampled"),
        ]
        for keys, value, reason in changes:
            with self.subTest(keys=keys):
                data = place = json.loads(original)
                for key in keys[:-1]:
                    place = place[key]
                place[keys[-1]] = value
                write(self.receipt, data)
                with self.assertRaisesRegex(ValueError, reason):
                    load()
        self.receipt.write_text(original)
        write(self.dest / f"{self.sampled}.pt", "changed")
        with self.assertRaisesRegex(ValueError, "sampled checkpoint"):
            load()

    def test_incomplete_grid(self):
        self.fixture()
        with self.assertRaises(FileNotFoundError):
            S.report(self.args)
        self.assertFalse((self.out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
