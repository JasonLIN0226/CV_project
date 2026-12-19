import unittest

import torch

from scripts.evaluate.native_rmbench_deploy import compatible_call


class NoisyHead(torch.nn.Linear):
    def predict(self, x, *, scale=1):
        noise = torch.rand(1)
        return self(x) + noise * scale


class TestCompatibility(unittest.TestCase):
    def test_failed_head_replays_same_noise_and_casts_only_when_required(self):
        torch.manual_seed(17)
        model = NoisyHead(3, 2)
        x = torch.ones(1, 3, dtype=torch.bfloat16)
        with torch.random.fork_rng(devices=[]):
            expected = [model.predict(x.float(), scale=7) for _ in range(2)]
            state = torch.get_rng_state().clone()
        audit = {}
        compatible_call(model, "predict", audit)
        actual = [model.predict(x, scale=7) for _ in range(2)]
        for want, got in zip(expected, actual):
            torch.testing.assert_close(want, got, rtol=0, atol=0)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(audit["predict"]["cast"])
        self.assertEqual(audit["predict"]["calls"], 2)
        self.assertEqual(x.dtype, torch.bfloat16)

    def test_native_fp32_path_is_unchanged(self):
        model = NoisyHead(2, 1)
        x = torch.rand(1, 2)
        with torch.random.fork_rng(devices=[]):
            expected = model.predict(x)
        audit = {}
        compatible_call(model, "predict", audit)
        self.assertTrue(torch.equal(model.predict(x), expected))
        self.assertFalse(audit["predict"]["cast"])

    def test_other_failures_are_not_suppressed(self):
        model = NoisyHead(2, 1)
        audit = {}
        compatible_call(model, "predict", audit)
        with self.assertRaisesRegex(RuntimeError, "shapes"):
            model.predict(torch.rand(1, 4))
        self.assertFalse(audit["predict"]["cast"])


if __name__ == "__main__":
    unittest.main()
