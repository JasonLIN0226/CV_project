"""CPU tests for the optional window hook. Native cases require the pinned upstream file."""

import hashlib
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.evaluate.native_mem0_window import window_eviction


SOURCE = Path(__file__).resolve().parents[1]/"build/native_bench/memory_bank.py"
SHA256 = "0f610e667ceb69865e3026e5f25366b24c9b3fcb2013198f06fc896dcecc1ff2"


class TestWindowContract(unittest.TestCase):
    def test_invalid_drops_are_atomic(self):
        class Window:
            training = False
            window_size = 1
            bank = {2: {"window": [torch.zeros(1, 4)]}}

            def _upd_to_window(self, episode_id, vector):
                raise AssertionError("Unexpected native write")

        bank = Window()
        for value in (-1, 2, 0.5, True, torch.tensor([0]), torch.tensor(False)):
            with self.subTest(value=value), self.assertRaises((IndexError, TypeError)):
                with window_eviction(bank, lambda candidates: value):
                    bank._upd_to_window(2, torch.ones(1, 4))
            self.assertNotIn("_upd_to_window", vars(bank))
            self.assertEqual(len(bank.bank[2]["window"]), 1)
            self.assertTrue(torch.equal(bank.bank[2]["window"][0], torch.zeros(1, 4)))

    def test_disabled_and_training_guard(self):
        bank = SimpleNamespace(training=True)
        with window_eviction(bank) as original:
            self.assertIs(bank, original)
        with self.assertRaises(RuntimeError), window_eviction(bank, lambda x: 0):
            self.fail("Training bank accepted")


class Classifier:
    def predict(self, summary):
        self.summary = summary.clone()
        return {"prob": (summary[:, :, -1] > 0).float()}


@unittest.skipUnless(SOURCE.is_file(), "Optional upstream Mem-0 source unavailable")
class TestNativeMem0Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
            raise AssertionError("Expected RMBench fbd96fc memory_bank.py")
        stubs = {
            "termcolor": SimpleNamespace(cprint=print),
            "source.utils": SimpleNamespace(BOLD="", RESET_BOLD=""),
        }
        with patch.dict(sys.modules, stubs):
            cls.MemoryBank = runpy.run_path(str(SOURCE))["MemoryBank"]

    def make_bank(self, size):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(182)
            return self.MemoryBank(hidden_dim=16, window_size=size, num_heads=8).eval()

    def test_fifo_matches_native_update_on_eval(self):
        original, hooked = self.make_bank(30), self.make_bank(30)
        hooked.load_state_dict(original.state_dict())
        original_cls, hooked_cls = Classifier(), Classifier()
        rng = torch.Generator().manual_seed(17)
        calls = 0

        def fifo(candidates):
            nonlocal calls
            self.assertEqual(candidates.shape, (31, 16))
            self.assertFalse(candidates.requires_grad)
            calls += 1
            return 0

        with window_eviction(hooked, fifo):
            for tick in range(80):
                eid = tick % 2
                x = torch.randn(1, 1, 16, generator=rng)
                text = torch.randn(1, 1, 16, generator=rng)
                a = original.update_on_eval(x, text, original_cls, eid)
                b = hooked.update_on_eval(x, text, hooked_cls, eid)
                self.assertTrue(torch.equal(a[0], b[0]))
                self.assertTrue(torch.equal(a[1], b[1]))
                self.assertEqual(a[2], b[2])
                self.assertTrue(torch.equal(original_cls.summary, hooked_cls.summary))
                torch.testing.assert_close(original.save_state(), hooked.save_state(), rtol=0, atol=0)
            self.assertEqual(calls, 20)
            self.assertEqual(hooked.get_memory_size(), {0: 31, 1: 31})
            for bank in (original, hooked):
                bank.reset([0])
            self.assertEqual(hooked.get_memory_size(), {1: 31})
            for bank, classifier in ((original, original_cls), (hooked, hooked_cls)):
                bank.update_on_eval(x, text, classifier, 0)
            self.assertEqual(calls, 20)
            torch.testing.assert_close(original.save_state(), hooked.save_state(), rtol=0, atol=0)
            saved = hooked.save_state()
            hooked.clear_episode(1)
            self.assertEqual(hooked.get_memory_size(), {0: 2})
            hooked.restore_state(saved)
            torch.testing.assert_close(original.save_state(), hooked.save_state(), rtol=0, atol=0)
            hooked.reset()
            self.assertEqual(hooked.get_memory_size(), {})
            self.assertEqual(hooked.end_signal_count, {})
        self.assertNotIn("_upd_to_window", vars(hooked))

    def test_only_candidate_vectors_anchor_protection_and_ranks(self):
        bank = self.make_bank(3)
        classifier = Classifier()
        candidate_ids, positions = [], []
        drops = iter((1, 3, 0, 3))

        def choose(candidates):
            self.assertEqual(candidates.shape, (4, 16))
            candidate_ids.append(candidates[:, 0].tolist())
            candidates.fill_(-50)
            return torch.tensor(next(drops))

        def record_positions(module, inputs):
            positions.append(inputs[0].tolist())

        handle = bank.window_position_encoder.register_forward_pre_hook(record_positions)
        self.addCleanup(handle.remove)
        text = torch.full((1, 1, 16), 999.)
        with window_eviction(bank, choose):
            for t in range(1, 8):
                x = torch.full((1, 1, 16), float(t))
                bank.update_on_eval(x, text, classifier, 0)
                self.assertTrue(torch.equal(x, torch.full_like(x, float(t))))
                self.assertEqual(bank.bank[0]["anchors"][0][0, 0].item(), 1)
        self.assertEqual(candidate_ids, [[1,2,3,4], [1,3,4,5], [1,3,4,6], [3,4,6,7]])
        self.assertEqual(positions, [[1], [2,1]] + [[3,2,1]]*4)
        self.assertEqual([v[0, 0].item() for v in bank.bank[0]["window"]], [3,4,6])
        bank.update_on_eval(torch.full_like(x, 8.), text, classifier, 0)
        self.assertEqual([v[0, 0].item() for v in bank.bank[0]["window"]], [4,6,8])


if __name__ == "__main__":
    unittest.main()
