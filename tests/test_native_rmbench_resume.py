"""Synthetic M1 task and real pinned evaluator loop, without GPU or simulator access."""

import ast
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.aggregate_results.native_rmbench import SOURCE, read_log
from scripts.evaluate import native_rmbench_resume as r
from scripts.evaluate.native_rmbench_trace import SCHEMA


ROOT = Path(__file__).resolve().parents[1]/"build/native_bench"/f"RMBench-{SOURCE}"
SCRIPT = ROOT/"script/eval_policy.py"
TASK = "put_back_block"
SEEDS = dict.fromkeys(range(100001, 100200, 2), 0)
HASHES = {key+"_sha256":"b"*64 for key in ("checkpoint", "config", "stats", "instructions")}


class Interrupted(RuntimeError):
    pass


@contextmanager
def workdir(path):
    old = Path.cwd()
    state = random.getstate()
    try:
        os.chdir(path)
        random.seed(21)
        yield
    finally:
        os.chdir(old)
        random.setstate(state)


class TestResume(unittest.TestCase):
    def setUp(self):
        flag = patch.dict(os.environ, {r.FIXED:"0"})
        flag.start()
        self.addCleanup(flag.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)/"result"
        self.selector = Path(temp.name)/"selector.pt"
        self.selector.write_bytes(b"selector")
        self.calls, self.completed = [], []
        self.interrupt, self.drift = None, False
        self.seeds = SEEDS
        self.setups, self.experts, self.checks = [], [], []
        self.bad_plan, self.bad_result, self.broken_setup = None, None, None

    def invoke(self, run, selector=None, provenance=HASHES):
        r.run_resumable(run, ROOT, self.out, TASK, ["native"], self.seeds, selector, provenance)

    def test_absent_flag_and_unrelated_directory(self):
        with patch.dict(os.environ, {r.KEY:""}):
            namespace = {"eval_policy":"original"}
            r.install_resume(namespace, {})
            self.assertEqual(namespace, {"eval_policy":"original"})
        self.out.mkdir()
        (self.out/"run.log").write_text("other work")
        with self.assertRaisesRegex(ValueError, "Unrelated"):
            self.invoke(self.fail)
        self.assertEqual((self.out/"run.log").read_text(), "other work")

    def test_identity_checkpoint_and_method_guards(self):
        def stop(*args):
            raise Interrupted()
        old = os.environ.get(r.KEY)
        with self.assertRaises(Interrupted):
            self.invoke(stop, self.selector)
        self.assertEqual(os.environ.get(r.KEY), old)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.invoke(stop, self.selector, dict(HASHES, checkpoint_sha256="c"*64))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.invoke(stop)
        with patch.dict(os.environ, {r.FIXED:"1"}), self.assertRaisesRegex(ValueError, "identity"):
            self.invoke(stop, self.selector)
        with patch.object(r, "_method", return_value={"another":"version"}):
            with self.assertRaisesRegex(ValueError, "identity"):
                self.invoke(stop, self.selector)
        self.selector.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.invoke(stop, self.selector)

    def test_damaged_prefix_and_lock_guard(self):
        def stop(*args):
            raise Interrupted()
        with self.assertRaises(Interrupted):
            self.invoke(stop)
        with r._lock(self.out/"identity.json"), self.assertRaises(BlockingIOError):
            self.invoke(stop)
        (self.out/"prefix.json").write_text(json.dumps(dict(state={}, identity="bad")))
        with self.assertRaisesRegex(ValueError, "damaged prefix"):
            self.invoke(stop)

    def fake_run(self, root, out, task, argv, released, selector, provenance):
        self.calls.append(out.name)
        out.mkdir()
        (out/"script").symlink_to(root/"script", target_is_directory=True)
        command = dict(source=SOURCE, argv=argv, selector=str(selector) if selector else None)
        (out/"command.json").write_text(json.dumps(command))
        with workdir(out):
            self.native(arm="selector" if selector else "m1mix", provenance=provenance)

    def native(self, arm, provenance):
        test = self
        audit = dict(task=TASK, arm=arm, device="test", torch="test", success=False)
        if arm == "selector":
            audit.update(selector_sha256=r._sha(self.selector.read_bytes()), drop_counts=[0]*31)
        for k in ("predict", "predict_action"):
            audit[k] = dict(calls=0, parameter_dtype="torch.float32", cast=False)
        trace = audit["trace"] = dict(task=TASK, schema=SCHEMA, episodes=[])
        observe, predict = audit["predict"], audit["predict_action"]
        log = Path("eval_log.txt")
        log.write_text(f"Eval log for {TASK} | Mem-0 | demo_clean | {arm}\nTimestamp: synthetic\n\n")
        model = SimpleNamespace(episode_id=0)
        args = dict(task_name=TASK, policy_name="Mem-0", task_config="demo_clean", ckpt_setting=arm,
                    clear_cache_freq=5, render_freq=0, log_file=str(log))

        class Task:
            eval_video_path, render_freq, step_lim = None, 0, 1

            def setup_demo(self, now_ep_num, seed, **kwargs):
                if not hasattr(self, "seed"):
                    test.calls[-1] = seed
                test.setups.append((now_ep_num, seed))
                if seed == test.broken_setup:
                    raise RuntimeError("setup failed")
                self.seed = seed
                self.plan_success = (bool(seed % 2) or test.drift) and seed != test.bad_plan
                self.take_action_cnt = 0
                self.eval_success = False
                self.index = now_ep_num

            def play_once(self):
                test.experts.append(self.seed)
                return {"info":{}}

            def check_success(self):
                test.checks.append(self.seed)
                return self.seed != test.bad_result

            def set_instruction(self, instruction):
                self.instruction = instruction

            def get_obs(self):
                return None

            def close_env(self, clear_cache=False):
                if self.take_action_cnt:
                    test.assertEqual(clear_cache, (self.index+2) % 5 == 0)
                    if test.interrupt == ("before", self.index+1):
                        raise Interrupted()

        def reset(agent):
            agent.episode_id += 1

        def step(env, agent, obs):
            test.assertEqual(agent.episode_id, env.index+1)
            observe["calls"] += 61
            predict["calls"] += 2
            if arm == "selector":
                audit["drop_counts"][1] += 31
            trace["episodes"].append(dict(seed=env.seed, setup=dict(choices={}, poses={"p":[0.]*7}),
                queries=[dict(q=q, device="cpu", rng_sha256="4"*64, action_sha256="0"*64) for q in (0, 30)]))
            env.eval_success = env.index % 3 == 0
            env.max_reward = float(env.eval_success)
            env.take_action_cnt = 1

        def descriptions(name, info, test_num):
            test.assertEqual(test_num, 100)
            return [{"unseen":random.random()}]

        env = Task()
        def progress(*parts):
            if "Success rate:" in str(parts):
                self.completed.append((env.index, env.seed, env.instruction))
                if self.interrupt == ("after", env.test_num):
                    raise Interrupted()

        scope = dict(print=progress, UnStableError=ArithmeticError,
                     eval_function_decorator=lambda _, fn: step if fn == "eval" else reset,
                     generate_episode_descriptions=descriptions,
                     np=SimpleNamespace(random=SimpleNamespace(choice=lambda x:x)))
        raw = SCRIPT.read_bytes()
        self.assertEqual(r._sha(raw), r.SCRIPT)
        tree = ast.parse(raw)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eval_policy"]
        exec(compile(tree, str(SCRIPT), "exec"), scope)
        r.install_resume(scope, audit)
        result = scope["eval_policy"](TASK, env, args, model, 100000, test_num=100, instruction_type="unseen")
        self.assertEqual(result, (max(self.seeds)+1, 34, 34.))
        audit.update(provenance, success=True, eval_log_sha256=r._sha(log.read_bytes()))
        Path("deployment.json").write_text(json.dumps(audit))

    @unittest.skipUnless(SCRIPT.is_file(), "Optional pinned evaluator absent")
    def test_requeue_mid_episode_and_after_last_native_row(self):
        for when in (("after", 3), ("before", 9), ("after", 100)):
            self.interrupt = when
            with self.assertRaises(Interrupted):
                self.invoke(self.fake_run, self.selector)
            self.assertFalse((self.out/"eval_log.txt").exists())
            state = json.loads((self.out/"prefix.json").read_bytes())["state"]
            self.assertEqual(len(state["audit"]["trace"]["episodes"]), len(self.completed))
        self.interrupt = None
        self.invoke(self.fake_run, self.selector)
        self.invoke(self.fail, self.selector)
        self.assertEqual(self.calls[:3], [100000, 100006, 100016])
        self.assertEqual(len(self.calls), 4)
        draws = random.Random(21)
        self.assertEqual(self.completed, [(i, seed, draws.random()) for i,seed in enumerate(SEEDS)])
        outcomes = read_log((self.out/"eval_log.txt").read_text(), TASK, "selector")
        self.assertEqual(list(outcomes), list(SEEDS))
        self.assertEqual(sum(outcomes.values()), 34)
        info = json.loads((self.out/"deployment.json").read_bytes())
        self.assertEqual(sum(info["drop_counts"]), 3100)
        self.assertEqual(info["predict_action"]["calls"], 200)
        self.assertEqual([x["seed"] for x in info["trace"]["episodes"]], list(SEEDS))
        self.assertEqual(len(list((self.out/"attempts").iterdir())), 4)

    @unittest.skipUnless(SCRIPT.is_file(), "Optional pinned evaluator absent")
    def test_seed_order_change_keeps_last_good_prefix(self):
        self.interrupt = ("after", 3)
        with self.assertRaises(Interrupted):
            self.invoke(self.fake_run)
        saved = (self.out/"prefix.json").read_bytes()
        self.interrupt, self.drift = None, True
        with self.assertRaisesRegex(ValueError, "seed at 3"):
            self.invoke(self.fake_run)
        self.assertEqual((self.out/"prefix.json").read_bytes(), saved)
        self.assertFalse((self.out/"eval_log.txt").exists())

    @unittest.skipUnless(SCRIPT.is_file(), "Optional pinned evaluator absent")
    def test_fixed_schedule_with_local_disagreements_and_requeue(self):
        os.environ[r.FIXED] = "1"
        self.seeds = dict.fromkeys([100001, *range(100008, 100206, 2)])
        self.drift, self.bad_plan, self.bad_result = True, 100008, 100012
        self.interrupt = ("after", 1)
        with self.assertRaises(Interrupted):
            self.invoke(self.fake_run, self.selector)
        self.assertTrue(json.loads((self.out/"identity.json").read_text())["fixed_seeds"])
        self.interrupt = None
        self.invoke(self.fake_run, self.selector)
        self.assertEqual(self.calls, [100001, 100008])
        self.assertEqual(self.experts, list(self.seeds))
        self.assertEqual(self.checks, [s for s in self.seeds if s != self.bad_plan])
        self.assertEqual(self.setups, [(i, s) for i,s in enumerate(self.seeds) for _ in range(2)])
        self.assertEqual([(i, s) for i,s,_ in self.completed], list(enumerate(self.seeds)))
        expected = [dict(seed=s, feasible=s not in (self.bad_plan, self.bad_result)) for s in self.seeds]
        audit = json.loads((self.out/"deployment.json").read_text())
        self.assertEqual(audit["expert_replay"], expected)
        self.assertEqual(list(read_log((self.out/"eval_log.txt").read_text(), TASK, "selector")), list(self.seeds))
        profile = json.loads((self.out/"identity.json").read_text())
        state = json.loads((self.out/"prefix.json").read_text())["state"]
        state["audit"]["expert_replay"][5]["seed"] = 100002
        with self.assertRaisesRegex(ValueError, "expert replay"):
            r._validate(profile, state)

    @unittest.skipUnless(SCRIPT.is_file(), "Optional pinned evaluator absent")
    def test_fixed_expert_setup_error_aborts_without_substitution(self):
        os.environ[r.FIXED] = "1"
        self.broken_setup = 100003
        with self.assertRaisesRegex(RuntimeError, "setup failed"):
            self.invoke(self.fake_run)
        self.assertEqual(self.setups, [(0, 100001), (0, 100001), (1, 100003)])
        self.assertEqual(self.experts, [100001])
        state = json.loads((self.out/"prefix.json").read_text())["state"]
        self.assertEqual(state["audit"]["expert_replay"], [dict(seed=100001, feasible=True)])
        self.assertFalse((self.out/"eval_log.txt").exists())

    def test_fixed_mode_requires_launch_identity(self):
        with patch.dict(os.environ, {r.KEY:"", r.FIXED:"1"}):
            with self.assertRaisesRegex(ValueError, "verified resume"):
                r.install_resume({}, {})

    @unittest.skipUnless(SCRIPT.is_file(), "Optional pinned evaluator absent")
    def test_no_preemption_and_partial_publication_recovery(self):
        self.invoke(self.fake_run)
        self.assertEqual(self.calls, [100000])
        self.assertEqual(len(self.completed), 100)
        state = json.loads((self.out/"prefix.json").read_bytes())["state"]
        self.assertEqual((self.out/"eval_log.txt").read_text(), state["log"])
        (self.out/"eval_log.txt").unlink()
        self.invoke(self.fail)
        self.assertEqual((self.out/"eval_log.txt").read_text(), state["log"])
        (self.out/"eval_log.txt").write_text("foreign")
        with self.assertRaisesRegex(ValueError, "Refusing"):
            self.invoke(self.fail)
        self.assertEqual((self.out/"eval_log.txt").read_text(), "foreign")


if __name__ == "__main__":
    unittest.main()
