"""Boundary tests for the independent stable pickup launcher. No SAPIEN required."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.evaluate import native_rmbench_stable_pickup as s


PUBLISHED = list(range(100000, 100100))
SEEDS = [k for k in PUBLISHED if k != 100058] + [100101]
SETUP = {"choices":{"object_ids":[4], "target_object_idx":0},
         "poses":{"object[0]":[0, 0, .7, 1, 0, 0, 0]}}
RUNTIME = dict(torch="2.6.0", cuda="12.4", device="NVIDIA L40S")


def fixture():
    return dict(task=s.TASK, source=s.fifo.SOURCE, method=s._sources()[s.SCAN.name],
                published_seeds=PUBLISHED, excluded=[100058], reserve=[100101], seeds=SEEDS,
                scans=[dict(rows=[dict(seed=k, stable=True, settled=SETUP) for k in SEEDS])],
                runtime=RUNTIME, trace=dict(task=s.TASK, schema=s.trace.SCHEMA, model_files={},
                    episodes=[dict(seed=x, setup=copy.deepcopy(SETUP)) for x in SEEDS]))


class StablePickup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "manifest.json"
        self.path.write_bytes(b"frozen")
        self.out = self.root / "independent"
        self.scan = self.root / "native_rmbench_stability.py"
        self.scan.write_bytes(b"preflight")
        self.replace(s, "SCAN", self.scan)
        self.manifest = fixture()
        self.info = dict(task=s.TASK, trace=copy.deepcopy(self.manifest["trace"]), **RUNTIME)
        self.reader = SimpleNamespace(read_manifest=lambda path, released:self.manifest,
                                      _snapshot=lambda env:SETUP,
                                      _fingerprint=lambda actual, expected, files:self.assertEqual(actual, expected))
        for p in (patch.dict(sys.modules, {"scripts.evaluate.native_rmbench_stability":self.reader}),
                  patch.dict(os.environ, {s.resume.FIXED:"1", "SLURM_JOB_ID":"123"})):
            p.start()
            self.addCleanup(p.stop)
        self.record = s.binding(self.path, PUBLISHED)[1]
        self.argv = ["stable", "--manifest", str(self.path), "--root", str(self.root),
                     "--out", str(self.out), "--task", s.TASK, "--execute"]

    def replace(self, obj, key, value):
        p = patch.object(obj, key, value)
        p.start()
        self.addCleanup(p.stop)

    def test_binding_and_eligibility(self):
        self.assertEqual(self.record["manifest_sha256"], s.resume._sha(b"frozen"))
        self.assertEqual(self.record["pickup_sha256"], s.resume._sha(s.pickup.HERE.read_bytes()))
        self.assertEqual(self.record["wrapper_sha256"], s.resume._sha(s.HERE.read_bytes()))
        original = self.manifest
        for bad in (dict(task="swap_T"), dict(source="changed"), dict(method="changed"),
                    dict(seeds=SEEDS[:-1]), dict(seeds=PUBLISHED), dict(reserve=[100058]),
                    dict(excluded=[], reserve=[], seeds=PUBLISHED), dict(excluded=[100050]),
                    dict(published_seeds=PUBLISHED[::-1])):
            self.manifest = dict(original, **bad)
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                s.binding(self.path, PUBLISHED)
        self.manifest = original
        self.reader.read_manifest = lambda path, published: (_ for _ in ()).throw(ValueError("scan receipt"))
        with self.assertRaisesRegex(ValueError, "scan receipt"):
            s.binding(self.path, PUBLISHED)

    def test_reject_drift_in_runtime_order_choice_or_pose(self):
        s.verify_setups(self.info, self.manifest)
        for key in RUNTIME:
            with self.assertRaisesRegex(ValueError, "runtime"):
                s.verify_setups(dict(self.info, **{key:"changed"}), self.manifest)
        actual = self.info["trace"]
        actual["episodes"].reverse()
        with self.assertRaisesRegex(ValueError, "schedule"):
            s.verify_setups(self.info, self.manifest)
        actual["episodes"].reverse()
        setup = actual["episodes"][2]["setup"]
        setup["poses"]["object[0]"][0] = 1e-6
        s.verify_setups(self.info, self.manifest)
        setup["poses"]["object[0]"][0] = .1
        with self.assertRaisesRegex(ValueError, "pose"):
            s.verify_setups(self.info, self.manifest)
        setup["choices"]["target_object_idx"] = 1
        with self.assertRaisesRegex(ValueError, "choices"):
            s.verify_setups(self.info, self.manifest)
        actual["model_files"] = {"unordered":[]}
        with self.assertRaisesRegex(ValueError, "enumeration"):
            s.verify_setups(self.info, self.manifest)

    def test_launcher_routes_both_arms_to_new_identity(self):
        invoked = []
        self.replace(s, "_load", lambda path, cache:(self.manifest, self.record))
        self.replace(s.fifo, "command", lambda *a:["python", "-u", "old"])
        original = s.resume._method
        old_env = os.environ.get(s.MANIFEST)

        def launch(run, root, out, task, argv, seeds, selector, provenance):
            self.assertEqual(seeds, SEEDS)
            self.assertEqual(argv[2], str(s.HERE))
            self.assertEqual(s.resume._method(selector), {**original(selector), **s._sources()})
            self.assertEqual(provenance["stability"], self.record)
            self.assertEqual(os.environ[s.MANIFEST], str(self.path))
            out.mkdir(parents=True)
            (out / "deployment.json").write_text(json.dumps(self.info))
            invoked.append(selector)

        def parent():
            self.assertNotIn("--manifest", sys.argv)
            for arm, selector in (("fifo", None), ("selector", self.root / "selector.pt")):
                argv = s.fifo.command(s.TASK)
                s.resume.run_resumable(None, self.root, self.out/arm/s.TASK, s.TASK, argv,
                                       dict.fromkeys(PUBLISHED), selector, {})

        self.replace(s.resume, "run_resumable", launch)
        self.replace(s.fifo, "main", parent)
        with patch.object(sys, "argv", self.argv):
            s.main()
        self.assertEqual(invoked, [None, self.root / "selector.pt"])
        self.assertIs(s.resume._method, original)
        self.assertEqual(os.environ.get(s.MANIFEST), old_env)

    def test_changed_manifest_cannot_attach_to_a_prefix(self):
        profile = dict(provenance=dict(stability=self.record), task=s.TASK, seeds=SEEDS,
                       command={"argv":["python", "-u", str(s.HERE)]})
        (self.root/"identity.json").write_text(json.dumps(profile))
        self.replace(s.pickup, "_install", lambda *a:self.fail("must reject before entering evaluator"))
        with patch.dict(os.environ, {s.resume.KEY:str(self.root)}), patch.dict(
                sys.modules, {"torch":SimpleNamespace(version=SimpleNamespace(cuda="12.4"))}):
            with self.assertRaisesRegex(ValueError, "manifest"):
                s._install({}, self.info, self.manifest, dict(self.record, manifest_sha256="wrong"))

    def test_no_new_setup_exclusion_or_replacement_on_instability(self):
        profile = dict(provenance=dict(stability=self.record), task=s.TASK, seeds=SEEDS,
                       command={"argv":["python", "-u", str(s.HERE)]})
        (self.root/"identity.json").write_text(json.dumps(profile))
        self.replace(s.pickup, "_install", lambda *a:None)
        visited = []

        def setup(seed):
            visited.append(seed)
            if len(visited) == 2:
                raise RuntimeError("unstable policy scene")

        def evaluate(task, env):
            env.setup_demo(seed=SEEDS[0])
            env.setup_demo(seed=SEEDS[0])

        env = SimpleNamespace(setup_demo=setup)
        namespace = dict(eval_policy=evaluate)
        with patch.dict(os.environ, {s.resume.KEY:str(self.root)}), patch.dict(
                sys.modules, {"torch":SimpleNamespace(version=SimpleNamespace(cuda="12.4"))}):
            s._install(namespace, self.info, self.manifest, self.record)
            with self.assertRaisesRegex(RuntimeError, "unstable policy scene"):
                namespace["eval_policy"](s.TASK, env)
        self.assertIs(env.setup_demo, setup)
        self.assertEqual(visited, [SEEDS[0]]*2)

    def test_fixed_seed_and_slurm_guards(self):
        with patch.object(sys, "argv", self.argv):
            with patch.dict(os.environ, {s.resume.FIXED:"0"}), self.assertRaisesRegex(ValueError, "FIXED"):
                s.main()
            with patch.dict(os.environ, {"SLURM_JOB_ID":""}), self.assertRaisesRegex(ValueError, "Slurm"):
                s.main()


class StableManifest(unittest.TestCase):
    def test_real_validator_including_rejected_reserve(self):
        from scripts.evaluate import native_rmbench_stability as scan

        files = {k:["model_data4.json"] for k in scan.OBJECTS}
        choices = dict(object_ids=[4], object_modelnames=[scan.OBJECTS[0]], target_object_idx=0)
        poses = {k:[0, 0, .7, 1, 0, 0, 0] for k in ("shelf", "object[0]", "target_object")}
        setup = dict(choices=choices, poses=poses)
        snapshot = dict(setup=setup, qpos=[0.]*14)
        rows = []
        accepted = 0
        for seed in [*scan.PUBLISHED, scan.FIRST_RESERVE, scan.FIRST_RESERVE+1]:
            stable = seed not in (100058, scan.FIRST_RESERVE)
            item = dict(seed=seed, episode_id=accepted, initial=snapshot, stable=stable,
                        unstable_objects=[] if stable else ["mouse"])
            if stable:
                item["settled"] = snapshot
                accepted += 1
            else:
                item["error"] = scan._reason(item)
            rows.append(item)
        one = dict(rows=rows, runtime=RUNTIME, model_files=files, trace_schema=s.trace.SCHEMA)
        document = scan._json(scan._combine([one, copy.deepcopy(one)], scan.PUBLISHED))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"manifest.json"
            path.write_bytes(document)
            path.with_suffix(".sha256").write_text(f"{scan._sha(document)}  {path.name}\n")
            manifest, binding = s.binding(path, scan.PUBLISHED)
            self.assertEqual(binding["excluded"], [100058, scan.FIRST_RESERVE])
            self.assertEqual(binding["reserve"], [scan.FIRST_RESERVE+1])
            s.verify_setups(dict(task=s.TASK, trace=manifest["trace"], **RUNTIME), manifest)
            path.write_bytes(document+b" ")
            with self.assertRaisesRegex(ValueError, "checksum"):
                s.binding(path, scan.PUBLISHED)


if __name__ == "__main__":
    unittest.main()
