"""Offline checks of passive native evaluator instrumentation."""
import copy
import json
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch

from scripts.evaluate.native_rmbench_deploy import compatible_call
from scripts.evaluate.native_rmbench_trace import ParityTrace, compare_traces


def scene():
    pose = Obj(p=[.1, -.1, .7], q=[1., 0., 0., 0.])
    actor = Obj(get_pose=lambda: pose)
    button = Obj(actor=Obj(get_root_pose=lambda: pose))
    return Obj(button=button, block=actor, mat_name="right", mat_lst=[actor]*4,
               block1=actor, block2=actor, block3_pose=pose, baskets=[actor]*3,
               with_block_basket_idx_1=2, with_block_basket_idx_2=1, empty_basket_idx=0,
               first_empty_mat_name="left", second_block_name="right", mat1=actor, mat2=actor,
               T_block1=actor, T_block2=actor, target_pose1=pose, target_pose2=pose,
               shelf=actor, object_modelnames=["010_mouse", "012_bell"], object_ids=[8, 4],
               target_object_idx=1, object=[actor, actor], target_object=actor)


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, 1))
        self.calls = 0

    def predict_action(self, x, state):
        self.calls += 1
        noise = torch.randn((1, 30, 16), dtype=x.dtype)
        return noise + torch.nn.functional.linear(state, self.weight)


def model_with_head():
    return Obj(iter=0, executor=Obj(action_model=Head()))


def capture(task="put_back_block", env=None):
    trace = ParityTrace(task)
    model = model_with_head()
    trace.attach(model)
    with torch.random.fork_rng(devices=[]):
        for seed in (100001, 100004):
            trace.on_setup(scene(), seed-1)
            trace.on_setup(env or scene(), seed)
            torch.random.default_generator.manual_seed(seed)
            for q in (0, 30, 60):
                model.iter = q
                model.executor.action_model.predict_action(torch.zeros(1), torch.zeros(1, 1))
    return json.loads(json.dumps(trace.data, allow_nan=False))


class TestTrace(unittest.TestCase):
    def test_all_native_task_shapes_and_skip_expert(self):
        for task in ("put_back_block", "rearrange_blocks", "swap_blocks", "swap_T", "observe_and_pickup"):
            with self.subTest(task=task):
                env = scene()
                if task == "swap_T":
                    env.target_pose1 = [*env.target_pose1.p, *env.target_pose1.q]
                trace = capture(task, env)
                self.assertEqual([r["seed"] for r in trace["episodes"]], [100001, 100004])
                self.assertEqual([r["q"] for r in trace["episodes"][0]["queries"]], [0, 30])
                result = compare_traces(trace, trace, expected_seeds=[100001, 100004])
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["queries"], 4)

    def test_observer_changes_neither_actions_nor_rng_even_on_dtype_retry(self):
        def rollout(instrument):
            model = model_with_head()
            head = model.executor.action_model
            audit = {}
            compatible_call(head, "predict_action", audit)
            if instrument:
                trace = ParityTrace("swap_blocks")
                trace.attach(model)
                trace.on_setup(scene(), 9)
            actions = []
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(9)
                for q in (0, 30, 60, 90):
                    model.iter = q
                    x = torch.ones((1, 1), dtype=torch.bfloat16)
                    actions.append(head.predict_action(x, x))
                next_rng = torch.get_rng_state()
            self.assertTrue(audit["predict_action"]["cast"])
            self.assertEqual(head.calls, 5)
            return torch.stack(actions), next_rng
        torch.testing.assert_close(rollout(True), rollout(False), rtol=0, atol=0)

    def test_choices_rng_pose_and_action_mismatch_diagnostics(self):
        order = ["assets/objects/010_mouse/model_data9.json", "assets/objects/010_mouse/model_data3.json"]
        with patch("scripts.evaluate.native_rmbench_trace.glob.glob", return_value=order):
            left = capture("observe_and_pickup")
        self.assertEqual(left["model_files"]["010_mouse"], ["model_data9.json", "model_data3.json"])
        right = copy.deepcopy(left)
        ep = right["episodes"][0]
        ep["setup"]["choices"]["object_ids"][1] = 7
        ep["setup"]["poses"]["object[0]"][2] += .003
        ep["queries"][1].update({k:v for k, v in ep["queries"][0].items() if k != "q"})
        result = compare_traces(left, right)
        self.assertFalse(result["ok"])
        text = " ".join(result["mismatches"])
        for token in ("choices", "object[0]", "seed 100001 q=30", "RNG", "action", "channel"):
            self.assertIn(token, text)

    def test_tiny_numerical_drift_warns_and_quaternion_sign_does_not_matter(self):
        base = capture()
        candidate = copy.deepcopy(base)
        first = candidate["episodes"][0]
        first["setup"]["poses"]["block"][3] *= -1
        self.assertEqual(compare_traces(base, candidate)["warnings"], [])
        first["setup"]["poses"]["block"][0] += .000001
        with patch.object(Head, "predict_action", lambda self, x, state: torch.randn((1, 30, 16)) + 1e-6):
            first["queries"] = capture()["episodes"][0]["queries"]
        result = compare_traces(base, candidate)
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(result["warnings"]), 3)
        self.assertGreater(result["max_abs_action_delta"], 0.)

    def test_missing_seed_or_query_and_bad_setup_fail_closed(self):
        base = capture()
        self.assertFalse(compare_traces(base, base, expected_seeds=[100001])["ok"])
        self.assertFalse(compare_traces(base, capture(env=Obj()))["ok"])
        self.assertFalse(compare_traces(None, base)["ok"])
        base["episodes"][0]["queries"].pop()
        self.assertFalse(compare_traces(base, base)["ok"])
        base["episodes"][0]["seed"] = 100004
        self.assertFalse(compare_traces(base, base)["ok"])

    def test_archived_bytes_checked_even_if_hash_field_matches(self):
        a = capture()
        b = copy.deepcopy(a)
        b["episodes"][0]["queries"][0]["actions_f32le"] = "AAAA"
        self.assertIn("Invalid normalized action bytes", compare_traces(a, b)["mismatches"][0])


if __name__ == "__main__":
    unittest.main()
