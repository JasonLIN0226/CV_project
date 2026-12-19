"""Native settings and stability decision contracts, without a simulator or policy."""
import argparse
import ast
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.evaluate import native_rmbench_stability as s


ROOT = Path(__file__).resolve().parents[1]/"build/native_bench"/f"RMBench-{s.SOURCE}"
CACHE = ROOT.parent/"released"
RUNTIME = dict(device="GPU", torch="test", cuda="test")
FILES = {name:["model_data0.json"] for name in s.OBJECTS}


@contextmanager
def workdir():
    old = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            yield
        finally:
            os.chdir(old)


def snapshot():
    values = [0., 0., 0., 1., 0., 0., 0.]
    choices = dict(object_modelnames=["010_mouse"], object_ids=[0], target_object_idx=0)
    return dict(qpos=[0.]*14, setup=dict(choices=choices, poses={
        k:values.copy() for k in ("shelf", "object[0]", "target_object")}))


def scan(rejected=()):
    rows, n = [], 0
    for seed in s._candidates():
        valid = seed not in rejected
        row = dict(seed=seed, episode_id=n, initial=snapshot(), stable=valid,
                   unstable_objects=[] if valid else ["010_mouse"])
        if valid:
            row["settled"] = snapshot()
            n += 1
        else:
            row["error"] = s._reason(row)
        rows.append(row)
        if n == 100:
            break
    return dict(rows=rows, model_files=deepcopy(FILES), runtime=RUNTIME.copy(), trace_schema=s.TRACE_SCHEMA)


class TestStabilitySelection(unittest.TestCase):
    def test_original_list_and_ordered_reserve(self):
        if (CACHE/"observe_and_pickup.txt").exists():
            raw = (CACHE/"observe_and_pickup.txt").read_text().splitlines()
            self.assertEqual(tuple(int(x.split(", ")[1][5:]) for x in raw if x.startswith("episode_id=")),
                             s.PUBLISHED)
        body = s._combine([scan(),scan()], dict.fromkeys(s.PUBLISHED))
        self.assertEqual(body["seeds"], list(s.PUBLISHED))
        self.assertEqual(body["excluded"] + body["reserve"], [])
        rows = scan({100058, 100102})
        body = s._combine([rows, deepcopy(rows)], s.PUBLISHED)
        self.assertEqual(body["seeds"], [k for k in s.PUBLISHED if k != 100058]+[100103])
        self.assertEqual(body["excluded"], [100058, 100102])
        self.assertEqual(body["reserve"], [100103])
        self.assertEqual(rows["rows"][59]["episode_id"], 58)
        self.assertEqual([ep["seed"] for ep in body["trace"]["episodes"]], body["seeds"])

    def test_ambiguity_and_wrong_seed_abort(self):
        good = scan({100058})
        changes = [
            lambda a:a["rows"][58].update(stable=True),
            lambda a:a["rows"][58].update(error="bad"),
            lambda a:a["rows"][58]["initial"]["setup"]["choices"].update(target_object_idx=1),
            lambda a:a["rows"][68].update(seed=100090),
            lambda a:a["rows"][89]["settled"]["qpos"].__setitem__(0, .001),
            lambda a:a["rows"][90]["settled"]["setup"]["poses"]["shelf"].__setitem__(0, .001),
            lambda a:a["model_files"]["010_mouse"].append("model_data1.json"),
            lambda a:a["runtime"].update(device="other"),
            lambda a:a["rows"].pop(),
        ]
        for change in changes:
            changed = deepcopy(good)
            change(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                s._combine([good, changed], s.PUBLISHED)
        with self.assertRaisesRegex(ValueError, "published"):
            s._combine([good, good], reversed(s.PUBLISHED))

    def test_manifest_recomputed_after_checksum_verification(self):
        report = s._combine([scan({100058}),scan({100058})], s.PUBLISHED)
        with workdir():
            path = Path("manifest.json")
            receipt = path.with_suffix(".sha256")
            contents = s._json(report)
            path.write_bytes(contents)
            receipt.write_text(f"{s._sha(contents)}  manifest.json\n")
            self.assertEqual(s.read_manifest(path, s.PUBLISHED), report)
            report["seeds"][0] += 9
            path.write_bytes(s._json(report))
            with self.assertRaisesRegex(ValueError, "checksum"):
                s.read_manifest(path, s.PUBLISHED)
            receipt.write_text(f"{s._sha(path.read_bytes())}  manifest.json\n")
            with self.assertRaisesRegex(ValueError, "evidence"):
                s.read_manifest(path, s.PUBLISHED)


@unittest.skipUnless((ROOT/"script/eval_policy.py").exists(), "Pinned RMBench source absent")
class TestNativeStability(unittest.TestCase):
    def test_original_evaluator_settings_without_policy_import(self):
        import yaml
        path = ROOT/"script/eval_policy.py"
        tree = ast.parse(path.read_bytes())
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                     and f.name in ("main", "parse_args_and_config", "get_camera_config")]
        obj = object()
        def camera(kind):
            return {"w":320, "h":240}
        scope = dict(argparse=argparse, sys=sys, os=os, yaml=yaml, Path=Path,
                     datetime=datetime, CONFIGS_PATH=str(ROOT/"task_config")+"/",
                     get_embodiment_config=lambda p:{"arm_joints_name":[["left"], ["right"]]},
                     class_decorator=lambda name:obj if name == s.TASK else self.fail())
        exec(compile(tree, str(path), "exec"), scope)
        scope["get_camera_config"] = camera
        args = ["script/eval_policy.py", "--config", str(CACHE/"deploy_policy.yml"),
                "--overrides", "--task_name", repr(s.TASK), "--ckpt_setting", repr("m1mix")]
        with workdir(), patch.object(sys, "argv", args), patch("builtins.print"):
            Path("task_config").symlink_to(ROOT/"task_config", target_is_directory=True)
            env, config = s._native(scope)
            self.assertIs(env, obj)
            self.assertEqual(config["task_name"], s.TASK)
            self.assertFalse(list(Path(".").rglob("_result.txt")))

    def test_two_scans_and_native_gate_with_one_persistent_failure(self):
        class UnStableError(Exception):
            pass
        source = ROOT/"envs/_base_task.py"
        tree = ast.parse(source.read_bytes())
        init, = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name=="_init_task_env_"]
        init.body = [n for n in init.body if n.lineno in (141,142)]
        scope = {"UnStableError":UnStableError}
        exec(compile(ast.Module(body=[init], type_ignores=[]), str(source), "exec"), scope)
        class Setup:
            setup_demo = scope["_init_task_env_"]
            def __init__(self):
                self.calls = 0
                self.closed = []
                self.robot = SimpleNamespace(get_left_arm_real_jointState=lambda:[0.]*7,
                                             get_right_arm_real_jointState=lambda:[0.]*7)
                self.object_modelnames = ["010_mouse"]
                self.object_ids = [0]
                self.target_object_idx = 0
                self.shelf = self.target_object = [0,0,0,1,0,0,0]
                self.object = [self.shelf]
            def check_stable(self):
                self.calls += 1
                return (False, ["010_mouse"]) if self.calls==59 else (True, [])
            def close_env(self, clear_cache):
                self.closed.append(clear_cache)

        first = None
        for _ in range(2):
            with workdir(), patch("builtins.print"):
                Path("envs").symlink_to(ROOT/"envs", target_is_directory=True)
                for name in s.OBJECTS:
                    path = Path("assets/objects")/name/"model_data0.json"
                    path.parent.mkdir(parents=True)
                    path.touch()
                env = Setup()
                result = s._scan(env, dict(clear_cache_freq=5), UnStableError, RUNTIME, first)
                self.assertEqual(env.calls, 101)
                self.assertEqual(sum(env.closed), 20)
                self.assertEqual(result["rows"][58]["error"], "Objects is unstable in seed(100058), unstable objects: 010_mouse")
                self.assertEqual(result["rows"][-1]["seed"], 100102)
                self.assertEqual(len(Path("rows.jsonl").read_text().splitlines()), 101)
                if first:
                    self.assertEqual(first, result)
                first = result
                env.setup_demo = lambda **kw: (_ for _ in ()).throw(UnStableError(result["rows"][58]["error"]))
                with self.assertRaises(UnStableError):
                    s._reset(env, dict(clear_cache_freq=5), UnStableError, 58, 100058)


if __name__ == "__main__":
    unittest.main()
