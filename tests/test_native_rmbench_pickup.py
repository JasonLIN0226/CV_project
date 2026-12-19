"""CPU checks for diagnostic-only pickup replay, without simulator dependencies."""

import ast
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.evaluate import native_rmbench_pickup as p
from scripts.evaluate import native_rmbench_resume as resume


ROOT = Path(__file__).resolve().parents[1]/"build/native_bench"/f"RMBench-{resume.SOURCE}"


@contextmanager
def native_tree():
    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


def extract(path, name, **bindings):
    source = ast.parse(Path(path).read_bytes())
    node, = [n for n in ast.walk(source) if isinstance(n, ast.FunctionDef) and n.name == name]
    module = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node],
                        type_ignores=[])
    exec(compile(module, path, "exec"), bindings)
    return bindings[name]


class TestPickupEntry(unittest.TestCase):
    def test_parent_and_child_bind_same_wrapper(self):
        from scripts.evaluate import native_rmbench_deploy as deploy

        methods = []
        old = resume.install_resume

        def parent():
            methods.append(resume._method(None))
            self.assertEqual(p.fifo.command(p.TASK, Path("unused"), Path("weights"))[2], str(p.HERE))
            with self.assertRaises(ValueError):
                p.fifo.command("swap_blocks", Path("unused"), Path("weights"))

        def child():
            methods.append(resume._method(None))
            self.assertIsNot(resume.install_resume, old)

        with patch.dict(os.environ, {resume.FIXED:"1"}):
            with patch.object(p.fifo, "command", return_value=["python", "-u", "old"]), \
                 patch.object(p.fifo, "main", parent), patch.object(sys, "argv", ["pickup", "--task", p.TASK]):
                p.main()
            with patch.object(deploy, "main", child), patch.object(sys, "argv", ["pickup", "--config"]):
                p.main()
        self.assertEqual(methods[0], methods[1])
        self.assertEqual(methods[0][p.HERE.name], hashlib.sha256(p.HERE.read_bytes()).hexdigest())
        self.assertNotIn(p.HERE.name, resume._method(None))
        self.assertIs(resume.install_resume, old)

    def test_wrong_task_or_unverified_replay(self):
        with patch.dict(os.environ, {resume.KEY:"unused", resume.FIXED:"1"}):
            with self.assertRaises(ValueError):
                p._install(self.fail, {}, {"task":"swap_T"})
        with patch.dict(os.environ, {resume.KEY:"", resume.FIXED:"1"}):
            with self.assertRaises(ValueError):
                p._install(self.fail, {}, {"task":p.TASK})
        with patch.dict(os.environ, {resume.FIXED:"0"}), self.assertRaises(ValueError):
            p.main()


@unittest.skipUnless((ROOT/"script/eval_policy.py").is_file(), "Pinned evaluator absent")
class TestNativePickup(unittest.TestCase):
    def setUp(self):
        ctx = native_tree()
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        flag = patch.dict(os.environ, {resume.KEY:"unused", resume.FIXED:"1"})
        flag.start()
        self.addCleanup(flag.stop)
        grasp = extract("envs/_base_task.py", "grasp_actor", Action=self.action_type())
        play = extract("envs/observe_and_pickup.py", "play_once")
        self.seeds, self.stages = [], []
        self.error = None
        self.failed = True
        self.audit = dict(task=p.TASK, expert_replay=[])
        test = self

        class Task:
            eval_video_path, render_freq, step_lim = None, 0, 1
            grasp_actor = grasp
            play_once = play

            def setup_demo(self, now_ep_num, seed, **kwargs):
                test.seeds.append(seed)
                if test.error == "setup":
                    raise AssertionError(p.ERROR)
                self.info = {"info":{"discarded":True}, "meta":9}
                self.plan_success = self.need_plan = True
                self.object = [SimpleNamespace(get_pose=lambda:SimpleNamespace(p=[-1]))]
                self.target_object_idx = self.take_action_cnt = self.get_obs_cnt = 0
                self.eval_success = False

            def delay(self, **kwargs):
                if test.error == "same_text":
                    raise AssertionError(p.ERROR)

            def add_wall(self):
                pass

            def move(self, *args, **kwargs):
                pass

            def choose_grasp_pose(self, *args, **kwargs):
                if test.error == "other":
                    raise AssertionError("unrelated expert failure")
                return (None, None) if test.failed else ([1], [1])

            def move_by_displacement(self, **kwargs):
                return []

            def close_env(self, clear_cache=False):
                pass

            def check_success(self):
                return True

            def set_instruction(self, instruction):
                pass

            def get_obs(self):
                return None

        self.env = Task()

    def action_type(self):
        path = "envs/utils/action.py"
        self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), p.ACTION_SHA)
        tree = ast.parse(Path(path).read_bytes())
        cls, = [x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "Action"]
        cls.body = [x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "__init__"]
        tree.body = [ast.parse("from __future__ import annotations").body[0], cls]
        scope = dict(ArmTag=str, _tolist=list)
        exec(compile(tree, path, "exec"), scope)
        return scope["Action"]

    def evaluate(self):
        def record(seed, feasible):
            self.audit["expert_replay"].append(dict(seed=seed, feasible=bool(feasible)))
            return True

        def descriptions(task, info, n):
            self.assertEqual(info, [{}])
            return [{"unseen":"instruction"}]

        def act(env, model, obs):
            self.assertTrue(env.plan_success)
            self.assertEqual(env.get_obs_cnt, 0)
            if self.error == "policy":
                # Even the exact pinned traceback must propagate outside the expert play.
                type(env).play_once(env)
            self.stages.append("policy")
            env.take_action_cnt, env.max_reward, env.eval_success = 1, 1., True

        def evaluator(task, env):
            scope = dict(print=lambda *a:None, _m1_record_expert=record,
                         generate_episode_descriptions=descriptions,
                         eval_function_decorator=lambda _, key:act if key=="eval" else lambda model:None,
                         np=SimpleNamespace(random=SimpleNamespace(choice=lambda x:x)))
            native = resume._continued(scope, [], 0, 0., [100018])
            args = dict(task_name=p.TASK, policy_name="Mem-0", task_config="demo_clean",
                        ckpt_setting="m1mix", clear_cache_freq=5, render_freq=0)
            return native(task, env, args, object(), 100000, test_num=1, instruction_type="unseen")

        namespace = dict(eval_policy=evaluator)
        p._install(lambda *a:None, namespace, self.audit)
        return namespace["eval_policy"](p.TASK, self.env)

    def test_native_missing_pose_releases_episode_for_policy(self):
        self.assertEqual(self.evaluate(), (100019, 1, 1.))
        self.assertEqual(self.audit["expert_replay"], [dict(seed=100018, feasible=False, expert_error=p.ERROR)])
        self.assertEqual(self.seeds, [100018, 100018])
        self.assertEqual(self.stages, ["policy"])

    def test_native_success_unchanged(self):
        self.failed = False
        self.assertEqual(self.evaluate(), (100019, 1, 1.))
        self.assertEqual(self.audit["expert_replay"], [dict(seed=100018, feasible=True)])

    def test_setup_policy_and_unrelated_failures_escape(self):
        for where in ("setup", "same_text", "policy", "other"):
            self.error = where
            with self.subTest(where=where), self.assertRaises(AssertionError):
                self.evaluate()
        self.assertEqual(self.stages, [])


if __name__ == "__main__":
    unittest.main()
