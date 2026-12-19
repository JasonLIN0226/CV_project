"""Synthetic receipts only. No checkpoint, simulator or GPU dependencies."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.aggregate_results import native_rmbench as m
from scripts.evaluate.native_rmbench_fifo import command
from scripts.evaluate.native_rmbench_trace import SCHEMA


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(task, arm, wins):
    header = f"Eval log for {task} | Mem-0 | demo_clean | {arm}\nTimestamp: test\n"
    return header + "".join(f"episode_id={i}, seed={100000+i}, result={'Success' if i in wins else 'Fail'}\n"
                            for i in range(m.N))


def trace(task):
    return dict(schema=SCHEMA, task=task, episodes=[
        dict(seed=100000+i, setup=dict(choices={}, poses={"block": [0, 0, 0, 1, 0, 0, 0]}),
             queries=[dict(q=q, rng_sha256="0"*64, action_sha256="1"*64) for q in (0, 30)])
        for i in range(m.N)])


def head(inputs, calls):
    return dict(calls=calls, parameter_dtype="torch.float32", cast=True,
                input_dtypes=["torch.bfloat16"]*inputs, original_error="expected same dtype")


class TestNativePair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cache = self.base / "release"
        self.fifo = self.base / "fifo/123"
        self.selector = self.base / "selector/124"
        self.train = self.base / "train/456"
        self.task = m.TASKS[0]
        info = dict(tasks={t: dict(global_task=t, success_rate=.5) for t in m.TASKS},
                    average_success_rate=.5, eval_settings=m.SETTINGS)
        put(self.cache / "task_instructions.json", info)
        for name in ("norm_stats.json", "deploy_policy.yml", "summary.md"):
            put(self.cache / name, {})
        (self.cache / (m.CHECKPOINT+".sha256")).write_text("a"*64+"  "+m.CHECKPOINT)
        for t in m.TASKS:
            (self.cache / (t+".txt")).write_text(log(t, "m1mix", range(50)))
        self.logs, self.report = m.audit(self.cache)
        receipt = self.base / "pinned.json"
        put(receipt, self.report)
        mocked = patch.object(m, "RECEIPT", receipt)
        mocked.start()
        self.addCleanup(mocked.stop)
        hashes = dict(checkpoint_sha256="a"*64, config_sha256=sha(self.cache/"deploy_policy.yml"),
                      stats_sha256=sha(self.cache/"norm_stats.json"),
                      instructions_sha256=sha(self.cache/"task_instructions.json"))
        selector = self.base / "selector-456/selector.pt"
        digest = "f"*64
        for arm, base in (("m1mix", self.fifo), ("selector", self.selector)):
            for t in m.TASKS:
                d = base/t
                argv = command(t, self.cache, self.base/m.CHECKPOINT, arm)
                put(d/"command.json", dict(source=m.SOURCE, argv=argv,
                    selector=str(selector) if arm == "selector" else None))
                wins = range(1, 53) if arm == "selector" and t == self.task else range(50)
                (d/"eval_log.txt").write_text(log(t, arm, wins))
                calls = 300 if arm == "m1mix" else 320
                receipt = dict(**hashes, eval_log_sha256=sha(d/"eval_log.txt"), arm=arm, task=t,
                               torch="2.6.0", device="NVIDIA A100", success=True, trace=trace(t),
                               predict=head(1, 100+30*calls), predict_action=head(2, calls))
                if arm == "selector":
                    receipt.update(selector_sha256=digest, drop_counts=[100+30*calls-3000]+[0]*30)
                put(d/"deployment.json", receipt)
        put(self.train/"manifest.json", dict(source=dict(**hashes, source=m.SOURCE, release=m.REVISION),
                                             demo_revision=m.DEMO))
        (self.train/"selector.sha256").write_text(digest+"  "+str(selector))
        put(self.train/"fit.json", dict(selector_sha256=digest, selected_epoch=1, budget=30, seed=17,
                                        epochs=1, train_queries=200, data_sha256=sha(self.train/"manifest.json")))
        put(self.train/"dev.json", dict(selector_sha256=digest, selected_epoch=1,
            checkpoints=[dict(epoch=1, checkpoint_sha256=digest, overall=dict(selector=.05))]))

    def check(self):
        return m.verified_pair(self.cache, self.logs, self.report, self.fifo, self.selector)

    def enable_replay(self):
        for root, rejected in ((self.fifo, {0, 1}), (self.selector, {0, 2, 3})):
            for task, seeds in self.logs.items():
                path = root/task/"deployment.json"
                replay = [dict(seed=k, feasible=i not in rejected) for i, k in enumerate(seeds)]
                put(path, dict(json.loads(path.read_text()), expert_replay=replay))

    def test_pickup_missing_grasp_is_only_an_expert_diagnostic(self):
        self.enable_replay()
        task = "observe_and_pickup"
        launcher = Path(m.__file__).resolve().parents[1]/"evaluate/native_rmbench_pickup.py"
        for base in (self.fifo, self.selector):
            d = base/task
            cmd = json.loads((d/"command.json").read_text())
            cmd["argv"][2] = str(launcher)
            put(d/"command.json", cmd)
            put(d/"identity.json", dict(command=cmd, fixed_seeds=True, method={launcher.name:sha(launcher)}))
            audit = json.loads((d/"deployment.json").read_text())
            audit["expert_replay"][18].update(feasible=False, expert_error="target_pose cannot be None for move action.")
            put(d/"deployment.json", audit)
        ref, new, protocol = self.check()
        self.assertEqual(protocol["tasks"][task]["missing_grasp"], dict(fifo=[100018], selector=[100018]))
        self.assertEqual((len(ref[task]), len(new[task])), (100, 100))
        self.assertEqual((ref[task][100018], new[task][100018]), (1, 1))
        audit["expert_replay"][18]["feasible"] = True
        put(d/"deployment.json", audit)
        with self.assertRaisesRegex(ValueError, "unexpected diagnostic"):
            self.check()

    def test_replay_reports_unfiltered_success(self):
        self.enable_replay()
        ref, new, protocol = self.check()
        self.assertEqual(protocol["seed_protocol"], "published_seed_replay")
        self.assertEqual(ref, self.logs)
        self.assertEqual(new[self.task][100000], 0)
        self.assertEqual(new[self.task][100001], 1)
        out = self.base / "report"
        out.mkdir()
        report = dict(candidate_minus_rerun=m.paired(ref, new, draws=100),
                      rerun_minus_release=m.paired(self.logs, ref, draws=100),
                      paired_protocol=protocol)
        m.write_comparison(out, self.logs, ref, new, report)
        with (out/"paired.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = ["expert_fifo_successes", "expert_selector_successes", "expert_fifo_only",
                "expert_selector_only", "expert_discordant"]
        self.assertEqual([int(rows[0][k]) for k in keys], [98, 97, 2, 1, 3])
        self.assertEqual([int(rows[-1][k]) for k in keys], [490, 485, 10, 5, 15])
        self.assertEqual([int(rows[-1][k]) for k in ("pairs", "fifo_successes", "selector_successes")],
                         [500, 250, 252])
        with (out/"paired_seeds.csv").open() as f:
            trials = list(csv.DictReader(f))
        self.assertEqual(len(trials), 500)
        self.assertEqual(trials[0]["expert_fifo_feasible"], "0")
        self.assertEqual(trials[0]["expert_selector_feasible"], "0")
        self.assertEqual(trials[1]["expert_selector_feasible"], "1")
        self.assertIn("bypasses the native feasibility filter", (out/"metrics.md").read_text())

    def test_replay_all_arms_and_tasks_required(self):
        self.enable_replay()
        for root in (self.fifo, self.selector):
            path = root/m.TASKS[-1]/"deployment.json"
            data = json.loads(path.read_text())
            del data["expert_replay"]
            put(path, data)
            with self.assertRaisesRegex(ValueError, "mixed expert replay"):
                self.check()

    def test_replay_rejects_malformed_or_unaligned_verdicts(self):
        self.enable_replay()
        path = self.fifo/self.task/"deployment.json"
        data = json.loads(path.read_text())
        records = data["expert_replay"]
        for bad in (None, records[:-1], records[::-1], [records[1], *records[1:]],
                    [dict(seed=100000, feasible=1), *records[1:]],
                    [dict(seed=100000.0, feasible=True), *records[1:]]):
            put(path, dict(data, expert_replay=bad))
            with self.assertRaisesRegex(ValueError, "expert replay"):
                self.check()

    def test_reports(self):
        out = self.base / "paired"
        args = ["test", "--cache", str(self.cache), "--rerun", str(self.fifo),
                "--candidate", str(self.selector), "--out", str(out)]
        with patch.object(sys, "argv", args), patch("builtins.print"):
            m.main()
        with (out/"paired.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual([int(rows[-1][k]) for k in ("wins", "losses", "ties")], [3, 1, 496])
        self.assertAlmostEqual(float(rows[-1]["delta_pp"]), .4)
        self.assertLess(float(rows[-1]["ci95_low_pp"]), float(rows[-1]["ci95_high_pp"]))
        with (out/"paired_seeds.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 500)
        self.assertIn("10,000", (out/"metrics.md").read_text())
        self.assertEqual(json.loads((out/"m1_audit.json").read_text())
                         ["candidate_minus_rerun"]["mean_success"], .504)

    def test_unpaired_audit_remains_log_only(self):
        for task in m.TASKS:
            (self.fifo/task/"deployment.json").unlink()
            (self.fifo/task/"command.json").unlink()
        for rerun in (False, True):
            out = self.base / f"audit-{rerun}"
            args = ["test", "--cache", str(self.cache), "--out", str(out)]
            if rerun:
                args += ["--rerun", str(self.fifo)]
            with patch.object(sys, "argv", args), patch("builtins.print"):
                m.main()
            report = json.loads((out/"m1_audit.json").read_text())
            if rerun:
                self.assertEqual(report.pop("rerun_minus_release")["mean_delta_pp"], 0)
            self.assertEqual(report, self.report)
            self.assertFalse((out/"paired.csv").exists())

    def test_receipt_checks(self):
        path = self.selector/self.task/"deployment.json"
        text = path.read_text()
        for key, value in (("device", "NVIDIA H100"), ("torch", "2.0"), ("success", False),
                           ("selector_sha256", "b"*64), ("stats_sha256", "b"*64),
                           ("eval_log_sha256", "b"*64), ("config_sha256", "b"*64),
                           ("checkpoint_sha256", "b"*64), ("instructions_sha256", "b"*64),
                           ("drop_counts", [0]*31), ("arm", "m1mix")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                put(path, dict(json.loads(text), **{key: value}))
                self.check()
        for k in ("predict", "predict_action"):
            changed = json.loads(text)
            changed[k].update(cast=False)
            del changed[k]["original_error"]
            put(path, changed)
            with self.assertRaisesRegex(ValueError, k):
                self.check()

    def test_drift_and_rng(self):
        path = self.selector/self.task/"deployment.json"
        data = json.loads(path.read_text())
        trial = data["trace"]["episodes"][0]
        trial["setup"]["poses"]["block"][0] = 1e-6
        put(path, data)
        _, _, protocol = self.check()
        self.assertTrue(protocol["tasks"][self.task]["trace"]["warnings"])
        trial["queries"][1]["rng_sha256"] = "2"*64
        put(path, data)
        with self.assertRaisesRegex(ValueError, "parity failed"):
            self.check()

    def test_training_and_overrides(self):
        (self.train/"selector.sha256").write_text("e"*64+"  selector.pt")
        with self.assertRaisesRegex(ValueError, "training data"):
            self.check()
        path = self.fifo/self.task/"command.json"
        data = json.loads(path.read_text())
        data["argv"][data["argv"].index("--seed")+1] = "12"
        put(path, data)
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.check()

    def test_seed_identity_and_coverage(self):
        folder = self.selector/self.task
        path = folder/"eval_log.txt"
        path.write_text(path.read_text().replace("seed=100099", "seed=111111"))
        receipt = folder/"deployment.json"
        put(receipt, dict(json.loads(receipt.read_text()), eval_log_sha256=sha(path)))
        with self.assertRaisesRegex(ValueError, "seed set"):
            self.check()
        receipt.unlink()
        with self.assertRaises(FileNotFoundError):
            self.check()


if __name__ == "__main__":
    unittest.main()
