"""Synthetic checks for the two-byte Fetch recurrent action control."""
import unittest

import numpy as np
import torch

from scripts.evaluate import physical_fetch_gru as gru


def cases(n, rng):
    action = rng.integers(0, 16, (n, 8), dtype=np.uint8)
    cls = rng.integers(0, 4, n)
    response = (2+3*cls[:, None]+rng.integers(-1, 2, (n, 8))).astype(np.uint8)
    labels = np.arange(16)[None, :, None] == (4*cls[:, None, None]+np.arange(3)[None, None, :])
    return 16*action+response, labels.astype(np.float64)


class FetchGRUTests(unittest.TestCase):
    def test_packed_representation(self):
        model = gru.Controller
        codes = torch.arange(1, 256, dtype=torch.uint8)
        self.assertTrue(torch.equal(model.pack(model.unpack(codes)), codes))
        self.assertEqual(model.pack(torch.tensor([-1., 0., 1.])).tolist(), [1, 128, 255])
        self.assertEqual(model.initial(4).tolist(), [[128, 128]]*4)

    def test_quantized_training_and_online_execution(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(29)
            model = gru.Controller(3)
        x = torch.arange(256).reshape(32, 8).to(torch.uint8)
        st, scores = model.predict(x)
        self.assertEqual(st.dtype, torch.uint8)
        self.assertEqual(st.numpy().nbytes, 2*len(x))
        prefix, _ = model.predict(x[:, :3])
        restored = torch.from_numpy(np.frombuffer(prefix.numpy().tobytes(), np.uint8).copy().reshape(-1, 2))
        for token in x[:, 3:].T:
            restored = model.step(restored, token)
        self.assertTrue(torch.equal(restored, st))
        torch.testing.assert_close(scores, model.logits(model.unpack(restored)).sigmoid())
        out = model(x)
        torch.testing.assert_close(out.sigmoid(), scores)
        out.sum().backward()
        self.assertGreater(model.cell.weight_hh.grad.abs().sum().item(), 0.)
        self.assertGreater(model.encoder[0].weight.grad.abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            model.step(st.float(), x[:, 0])
        with self.assertRaises(ValueError):
            model.step(st, x)

    def test_decisions_and_state_budget(self):
        rng = np.random.default_rng(44)
        x, y = cases(256, rng)
        dev, expected = cases(128, rng)
        report = gru.fit(x, y, dev)
        self.assertEqual(report["updates"], 4*60)
        self.assertEqual(report["parameter_count"], 9864)
        self.assertEqual(report["threads"], 1)
        self.assertEqual(report["writes"], dev.size)
        self.assertEqual(report["action_tables"], len(dev))
        self.assertEqual(report["state"].shape, (len(dev), 2))
        self.assertEqual(report["state"].nbytes, len(dev)*report["bytes"])
        self.assertEqual(report["scores"].shape, expected.shape)
        self.assertTrue(np.all((0 <= report["scores"]) & (report["scores"] <= 1)))
        np.testing.assert_array_equal(report["decisions"], report["scores"].argmax(1))
        self.assertGreater((report["decisions"] == expected.argmax(1)).mean(), .9)

    def test_caller_state_and_training_are_isolated_from_dev(self):
        rng = np.random.default_rng(70)
        x, y = cases(129, rng)
        dev, _ = cases(13, rng)
        data = [x.copy(), y.copy(), dev.copy()]
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()
        threads = torch.get_num_threads()
        a = gru.fit(x, y, dev, seed=43, epochs=4)
        b = gru.fit(x, y, dev, seed=43, epochs=4)
        c = gru.fit(x, y, np.vstack((dev[::-1], ~dev)), seed=43, epochs=4)
        self.assertEqual(a["updates"], 12)
        for k in ("state", "decisions", "scores"):
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_allclose(a[k], c[k][:len(dev)][::-1], atol=1e-6, rtol=0.)
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        for before, now in zip(numpy_state, np.random.get_state()):
            np.testing.assert_array_equal(before, now)
        for before, now in zip(data, (x, y, dev)):
            np.testing.assert_array_equal(before, now)

    def test_input_limits_and_singleton_case(self):
        x = np.full((1, 1), 255, np.uint8)
        y = np.zeros((1, 16, 1), bool)
        self.assertEqual(gru.fit(x, y, x, epochs=1)["decisions"].shape, (1, 1))
        for args in ((x, y, x.astype(int)), (x.astype(float), y, x), (x, y[:, :-1], x),
                     (x, y+np.nan, x), (x, y-1, x), (x, y+2, x), (x, y[:, :, 0], x),
                     (x[:0], y, x), (x, y, x[:, :0]), (x, y, x, 12, 0)):
            with self.assertRaises(ValueError):
                gru.fit(*args)


if __name__ == "__main__":
    unittest.main()
