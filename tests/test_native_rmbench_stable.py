"""Full synthetic execution receipts. No simulator or model dependencies."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

from scripts.aggregate_results import native_rmbench as m
from scripts.aggregate_results import native_rmbench_stable as report
from scripts.evaluate import native_rmbench_stability as scan
from scripts.evaluate import native_rmbench_stable_pickup as stable

if __package__:
    from . import test_native_rmbench_paired as paired
    from .test_native_rmbench_stability import scan as make_scan
else:
    import test_native_rmbench_paired as paired
    from test_native_rmbench_stability import scan as make_scan


def reseed(text, seeds):
    iterator = iter(seeds)
    return re.sub("seed=[0-9]+", lambda _: f"seed={next(iterator)}", text)


class StableReport(unittest.TestCase):
    def setUp(self):
        case = self.case = paired.TestNativePair()
        case.setUp()
        self.addCleanup(case.doCleanups)
        task = stable.TASK
        public = case.cache / (task+".txt")
        public.write_text(reseed(public.read_text(), scan.PUBLISHED))
        case.logs, case.report = m.audit(case.cache)
        paired.put(m.RECEIPT, case.report)
        case.enable_replay()
        self.path = case.base / "stability/765/manifest.json"
        self.path.parent.mkdir(parents=True)
        config = patch.object(scan, "CONFIG", paired.sha(case.cache/"deploy_policy.yml"))
        config.start()
        self.addCleanup(config.stop)
        scans = [make_scan({100058, 100102}) for _ in range(2)]
        body = scan._combine(scans, case.logs[task])
        self.save_manifest(body)
        manifest, binding = stable.binding(self.path, case.logs[task])
        self.nested = Path("stable_pickup/765")/task
        for root in (case.fifo, case.selector):
            for t in m.TASKS:
                folder = root/t
                cmd = report._json(folder/"command.json")
                info = report._json(folder/"deployment.json")
                seeds = list(case.logs[t])
                method = report.resume._method(cmd["selector"])
                provenance = {k: info[k] for k in ("checkpoint_sha256", "config_sha256",
                                                   "stats_sha256", "instructions_sha256")}
                if t == task:
                    nested = root/self.nested
                    nested.parent.mkdir(parents=True)
                    folder.rename(nested)
                    folder = nested
                    seeds = manifest["seeds"]
                    cmd["argv"][2] = str(stable.HERE)
                    paired.put(folder/"command.json", cmd)
                    method.update(stable._sources())
                    provenance.update(stability=binding)
                    info.update(**manifest["runtime"], stability=binding)
                    info["trace"]["model_files"] = manifest["trace"]["model_files"]
                    for i, row in enumerate(manifest["trace"]["episodes"]):
                        info["trace"]["episodes"][i].update(row)
                        info["expert_replay"][i]["seed"] = row["seed"]
                    info["expert_replay"][0]["expert_error"] = "target_pose cannot be None for move action."
                    log = folder/"eval_log.txt"
                    text = reseed(log.read_text(), seeds)
                    if root == case.selector:
                        text = text.replace("seed=100103, result=Fail", "seed=100103, result=Success")
                    log.write_text(text)
                    info["eval_log_sha256"] = paired.sha(log)
                    paired.put(folder/"deployment.json", info)
                paired.put(folder/"identity.json", dict(schema="native-m1-resume-v1", command=cmd,
                    task=t, arm=info["arm"], seeds=seeds, fixed_seeds=True, provenance=provenance,
                    selector_sha256=info.get("selector_sha256"), method=method))

    def save_manifest(self, body):
        self.path.write_bytes(scan._json(body))
        self.path.with_suffix(".sha256").write_text(f"{paired.sha(self.path)}  manifest.json\n")

    def verify(self):
        return report.verify(self.case.cache, self.case.fifo, self.case.selector, self.path)

    def test_complete_cli_and_bounds(self):
        out = self.case.base/"stable-report"
        args = ["stable", "--cache", str(self.case.cache), "--rerun", str(self.case.fifo),
                "--candidate", str(self.case.selector), "--manifest", str(self.path), "--out", str(out)]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
            report.main()
        data = json.loads((out/"stable_audit.json").read_text())
        pickup, total = data["local_pairs"][-2:]
        self.assertEqual((total["pairs"], total["wins"], total["losses"], total["delta_pp"]), (500, 4, 1, .6))
        self.assertEqual((pickup["pairs"], pickup["wins"], pickup["expert_discordant"]), (100, 1, 3))
        self.assertEqual(data["paired_seed_bootstrap"]["replicates"], 10000)
        pickup, total = data["published_overlap"][-2:]
        self.assertEqual((total["pairs"], total["wins"], total["losses"]), (499, 3, 1))
        self.assertEqual((total["delta_min_pp"], total["delta_max_pp"]), (.2, .6))
        self.assertEqual((pickup["delta_min_pp"], pickup["delta_max_pp"]), (-1., 1.))
        self.assertEqual((pickup["selector_min_pct"], pickup["selector_max_pct"]), (50., 51.))
        with (out/"matched_trials.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 501)
        reserve, = [r for r in rows if r["source"] == "reserve"]
        absent, = [r for r in rows if r["source"] == "unavailable"]
        self.assertEqual((absent["seed"], absent["fifo"], absent["selector"]), ("100058", "", ""))
        self.assertEqual((reserve["seed"], reserve["released"], reserve["selector"]), ("100103", "", "1"))
        self.assertIn("could not be reproduced", (out/"metrics.md").read_text())
        with self.assertRaisesRegex(ValueError, "empty directory"):
            report.write(out, data, rows)

    def test_interarm_agreement_insufficient_on_altered_setups(self):
        for root in (self.case.fifo, self.case.selector):
            path = root/self.nested/"deployment.json"
            data = report._json(path)
            data["trace"]["episodes"][0]["setup"]["poses"]["shelf"][0] += .02
            paired.put(path, data)
        with self.assertRaisesRegex(ValueError, "pose differs"):
            self.verify()

    def test_checks_inputs_on_all_five_tasks(self):
        for task, name, update in [
            (self.nested, "identity", lambda d: d["method"].update({stable.HERE.name:"0"*64})),
            (self.case.task, "identity", lambda d: d.update(fixed_seeds=False)),
            (self.nested, "deployment", lambda d: d.update(eval_log_sha256="a"*64)),
            (self.nested, "deployment", lambda d: d["stability"].update(manifest_sha256="f"*64)),
            (self.nested, "deployment", lambda d: d["drop_counts"].__setitem__(0, 5)),
            (self.nested, "deployment", lambda d: d["expert_replay"].reverse()),
            (self.nested, "deployment", lambda d: d["predict_action"].update(input_dtypes=["torch.float32"]*2)),
            (self.nested, "deployment", lambda d: d["trace"]["episodes"][0]["queries"][1].update(rng_sha256="3"*64)),
            (self.nested, "command", lambda d: d["argv"].__setitem__(21,"60")),
            (self.nested, "command", lambda d: d["argv"].__setitem__(2, "native_rmbench_pickup.py")),
        ]:
            path = self.case.selector/task/(name+".json")
            contents = path.read_bytes()
            data = json.loads(contents)
            update(data)
            paired.put(path, data)
            with self.subTest(task=task, name=name, update=update), self.assertRaises(ValueError):
                self.verify()
            path.write_bytes(contents)

    def test_recompute_schedule_even_with_matching_checksum(self):
        data = report._json(self.path)
        data["scans"][0]["rows"][58]["stable"] = True
        self.save_manifest(data)
        with self.assertRaisesRegex(ValueError, "Asymmetric"):
            self.verify()

    def test_training_evidence_required(self):
        path = self.case.train/"fit.json"
        paired.put(path, dict(report._json(path), selected_epoch=2))
        with self.assertRaisesRegex(ValueError, "development-selected"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
