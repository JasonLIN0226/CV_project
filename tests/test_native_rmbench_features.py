"""Synthetic CPU checks for pinned M1 feature, memory, flow and credit alignment."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts.evaluate import native_rmbench_features as F
from scripts.evaluate.native_mem0_window import window_eviction
from bounded_memory.methods.sampled_risk import sampled_risk

ROOT = Path(__file__).resolve().parents[1] / "build/native_bench" / f"RMBench-{F.SOURCE}"


class Tokens(dict):
    def __getattr__(self, key):
        return self[key]


class Qwen:
    def __init__(self):
        self.calls = []

    def build_qwenvl_inputs(self, frames, instructions, **kwargs):
        self.calls.append((frames, instructions, kwargs))
        return Tokens(input_ids=torch.tensor([f[0].getpixel((0, 0)) for f in frames]))

    def __call__(self, input_ids, output_attentions, output_hidden_states, return_dict):
        assert not output_attentions and output_hidden_states and return_dict
        return SimpleNamespace(hidden_states=(None, input_ids.to(torch.bfloat16)))

    def extract_features(self, ids, last):
        values = last[:, :2, None].expand(-1, -1, 2048)
        return values[:, :1], values[:, 1:]


class TestExtraction(unittest.TestCase):
    def test_query_boundary_and_action_channels(self):
        self.assertEqual(F.eligible_queries(90), [])
        self.assertEqual(F.eligible_queries(91), [60])
        self.assertEqual(F.eligible_queries(120), [60])
        self.assertEqual(F.eligible_queries(121), [60, 90])
        self.assertEqual(F.CHANNELS, (*range(6), *range(7, 13), 14, 15))

    def test_numeric_safe_checkpoint_and_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.pt"
            state = {"k": torch.arange(4)}
            torch.save({"model_state_dict": state, "metadata": np.arange(20, dtype=np.uint32)}, path)
            torch.testing.assert_close(F._read_state(path, F._sha(path)), state)
            with self.assertRaisesRegex(ValueError, "digest"):
                F._read_state(path, "changed")

    def test_demo_extraction_resume_and_pinned_language(self):
        model = SimpleNamespace(qwen_model=Qwen())
        receipt = json.loads(F.RECEIPT.read_text())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "000004.npz"
            rgb = np.zeros((3, 224, 224, 3), np.uint8)
            rgb[:] = [23, 19, 7]
            rgb[2, 0, 0] = [29, 17, 3]
            state = np.arange(48, dtype=np.float32).reshape(3, 16)
            fields = dict(episode_index=4, task="swap_blocks", instruction="three traies", split="dev")
            np.savez(path, **fields, rgb=rgb, state=state, action=state+1, queries=np.array([], np.int64))
            row = dict(**fields, length=3, path=path.name, queries=[], sha256=F._sha(path))
            instructions = {"swap_blocks": {"global_task": fields["instruction"]}}
            args = (row, root, root, model, instructions, receipt, 2)
            self.assertEqual(F._episode(*args), "extracted")
            result = torch.load(root / "episode_000004.pt", weights_only=True)
            self.assertEqual(result["image"].shape, (3, 2048))
            self.assertEqual(result["image"].dtype, torch.bfloat16)
            self.assertEqual(result["image"][:, 0].tolist(), [23, 23, 29])
            self.assertEqual(result["text"][:, 0].tolist(), [19, 19, 17])
            torch.testing.assert_close(result["state"], torch.from_numpy(state))
            torch.testing.assert_close(result["action"], torch.from_numpy(state+1))
            self.assertEqual(result["provenance"]["demo_sha256"], F._sha(path))
            self.assertEqual(result["episode_id"], 4)
            self.assertEqual(result["queries"], [])
            self.assertEqual(F._episode(*args), "verified existing")
            self.assertEqual(len(model.qwen_model.calls), 2)
            for frames, texts, kwargs in model.qwen_model.calls:
                self.assertEqual(texts, ["three traies"] * len(frames))
                self.assertEqual(kwargs, dict(system_prompt=None, add_summary_token=False,
                                              add_generation_prompt=False, max_length=128))
            instructions["swap_blocks"]["global_task"] = "three trays"
            with self.assertRaisesRegex(ValueError, "instruction"):
                F._episode(*args)


class ActionEncoder(nn.Module):
    def forward(self, x, times):
        return .15*x + .001*times[:, None, None]


class TinyDenoiser(nn.Module):
    def forward(self, hidden_states, encoder_hidden_states, timestep):
        return (hidden_states + hidden_states[:, :1] + encoder_hidden_states.mean(dim=1, keepdim=True)
                - .0001*timestep[:, None, None])


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(action_horizon=30, action_dim=16, add_pos_embed=True)
        self.num_inference_timesteps = 8
        self.num_timestep_buckets = 1000
        self.action_horizon = 30
        self.state_encoder = nn.Linear(16, 16)
        self.action_encoder = ActionEncoder()
        self.position_embedding = nn.Embedding(30, 16)
        self.model = TinyDenoiser()
        self.action_decoder = nn.Linear(16, 16)


def dummy_episode(i):
    g = torch.Generator().manual_seed(i)
    return dict(episode_id=i, image=torch.randn(121, 16, generator=g),
                text=torch.randn(121, 16, generator=g), state=torch.randn(121, 16, generator=g),
                action=torch.randn(121, 16, generator=g))


@unittest.skipUnless(ROOT.is_dir(), "Stage the pinned public RMBench source to check native parity")
class TestNativeCost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = F._verify_policy(ROOT) / "source/models/execution_module"
        prefix = "source.models.execution_module.action_model.flow_matching_head."
        with patch.dict(sys.modules, {
            "termcolor": SimpleNamespace(cprint=print),
            "source.utils": SimpleNamespace(BOLD="", RESET_BOLD=""),
            "transformers": SimpleNamespace(PretrainedConfig=object),
            "transformers.feature_extraction_utils": SimpleNamespace(BatchFeature=dict),
            prefix+"action_encoder": SimpleNamespace(SinusoidalPositionalEncoding=None, swish=None),
            prefix+"cross_attention_dit": SimpleNamespace(DiT=None),
        }):
            cls.Bank = runpy.run_path(str(src / "memory_bank/memory_bank.py"))["MemoryBank"]
            cls.Classifier = runpy.run_path(str(src / "classifier/subtask_classifier.py"))["SubtaskEndClassifier"]
            cls.Head = runpy.run_path(str(src / "action_model/ActionHeader.py"))["FlowmatchingActionHead"]
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27)
            self.model = nn.Module()
            self.model.memory_bank = self.Bank(hidden_dim=16, window_size=30, num_heads=4)
            self.model.classifier = self.Classifier([48, 8])
            self.model.action_model = ToyHead()
            self.model.eval().requires_grad_(False)
        self.episodes = [dummy_episode(i) for i in (125, 73)]
        self.cost = F.ActionCost(self.model, self.episodes, seed=17, batch_size=2)
        self.rows = torch.tensor([0, 1, 0])
        self.clock = torch.tensor([29, 59, 29])
        self.kept = torch.stack([torch.arange(30, 60), torch.arange(0, 60, 2), torch.arange(30)])

    @torch.inference_mode()
    def native(self, row, t, chosen):
        ep = self.episodes[row]
        q = t + 31
        bank = self.model.memory_bank
        bank.reset()
        dtype = next(self.model.classifier.parameters()).dtype
        classifier = SimpleNamespace(predict=lambda x: self.model.classifier.predict(x.to(dtype)))
        keep = set(chosen.tolist())
        indices = list(range(30))
        def drop(pool):
            indices.append(tick)
            i = next(i for i, v in enumerate(indices) if v not in keep)
            indices.pop(i)
            return i
        with window_eviction(bank, drop):
            for tick in range(q):
                bank.update_on_eval(ep["image"][tick][None, None], ep["text"][tick][None, None],
                                    classifier, 0)
        self.assertEqual(indices, chosen.tolist())
        window, anchor, flag = bank.update_on_eval(ep["image"][q][None, None], ep["text"][q][None, None],
                                                   classifier, 0)
        summary = torch.cat([window, anchor, ep["text"][q][None, None]], dim=1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(F.noise_seed(17, ep["episode_id"], q, 0))
            state = ep["state"][q][None, None].to(summary.dtype)
            output = self.Head.predict_action(self.model.action_model, summary.float(), state.float())
        return summary[0], flag, output[0]

    def test_streamed_native_bank_classifier_and_sampler(self):
        predictions = self.cost.predict(self.rows, self.clock, self.kept)
        self.assertFalse(self.model.memory_bank.bank)
        for i in range(len(self.rows)):
            row, t = self.rows[i].item(), self.clock[i].item()
            summary, flag, expected = self.native(row, t, self.kept[i])
            ep = self.episodes[row]
            current = ep["image"][t+31][None]
            actual, flags = F._summary(self.model, current, ep["image"][self.kept[i]][None],
                                       ep["image"][:1], ep["text"][t+31][None])
            self.assertEqual(flags.item(), flag)
            torch.testing.assert_close(actual[0], summary, rtol=0, atol=0)
            torch.testing.assert_close(predictions[i], expected, rtol=1e-5, atol=2e-6)

    def test_bfloat16_bank_with_fp32_heads(self):
        self.model.memory_bank = self.Bank(hidden_dim=16, window_size=30, num_heads=4,
                                           dtype=torch.bfloat16).eval().requires_grad_(False)
        for episode in self.episodes:
            for key in ("image", "text"):
                episode[key] = episode[key].bfloat16()
        cost = F.ActionCost(self.model, self.episodes)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = cost.predict(self.rows[:1], self.clock[:1], self.kept[:1])
        summary, _, expected = self.native(0, 29, self.kept[0])
        self.assertEqual(summary.dtype, torch.bfloat16)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result[0], expected, rtol=1e-5, atol=2e-6)

    def test_rejected_frames_targets_and_future_are_invisible_to_prediction(self):
        args = self.rows[:1], self.clock[:1], self.kept[:1]
        result = self.cost.predict(*args)
        ep = self.episodes[0]
        ep["image"][1:30] = ep["image"][61:] = torch.nan
        for key in ("state", "text"):
            ep[key][:60] = ep[key][61:] = torch.nan
        ep["action"][:] = torch.nan
        torch.testing.assert_close(self.cost.predict(*args), result, rtol=0, atol=0)
        ep["image"][0] += torch.arange(16)
        self.assertFalse(torch.equal(self.cost.predict(*args), result))

    def test_rng_independent_of_path_order_and_batch_size(self):
        args = self.rows, self.clock, self.kept
        saved = torch.random.get_rng_state()
        result = self.cost.predict(*args)
        alternate = F.ActionCost(self.model, self.episodes, seed=17, batch_size=1)
        idx = torch.tensor([1, 2, 0, 0])
        torch.testing.assert_close(alternate.predict(*(x[idx] for x in args)), result[idx])
        second = F.ActionCost(self.model, self.episodes, seed=17, replicate=1)
        self.assertFalse(torch.equal(result, second.predict(*args)))
        torch.testing.assert_close(saved, torch.random.get_rng_state())
        self.assertFalse(result.requires_grad)

    def test_loss_alignment_padding_and_repeat_guard(self):
        args = (self.rows[:1], self.clock[:1], self.kept[:1])
        predicted = self.cost.predict(*args)
        action = self.episodes[0]["action"]
        action[60:90] = predicted[0]
        action[60:90, [6, 13]] = 1.e5
        action[59] = action[90] = 1.e5
        self.assertEqual(self.cost(*args).item(), 0.)
        action[60, 14] += 3.
        self.assertAlmostEqual(self.cost(*args).item(), 9/(30*14), places=6)
        for step in (-1, 0, 28, 30, 89):
            with self.assertRaises(ValueError):
                self.cost(args[0], torch.tensor([step]), args[2])
        for bad in (torch.arange(31, 61), torch.zeros(30, dtype=torch.long), -torch.arange(30)):
            with self.assertRaises(ValueError):
                self.cost(args[0], args[1], bad[None])

    def test_sampled_risk_integration(self):
        logits = nn.Parameter(torch.zeros(31))
        weights = torch.zeros(30)
        weights[-1] = 1.
        result = sampled_risk(lambda rows, t, pool: logits.expand(len(rows), -1),
                              self.cost, self.rows[:2], weights, budget=30, paths=3,
                              generator=torch.Generator().manual_seed(9))
        self.assertEqual(result.returns.shape, (30, 2, 3))
        torch.testing.assert_close(result.returns[0], result.returns[-1])
        result.loss.mean().backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0.)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))


if __name__ == "__main__":
    unittest.main()
