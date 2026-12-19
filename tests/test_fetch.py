import json
import unittest
from pathlib import Path

import numpy as np

from retention.environments import fetch, fetch_controls
from retention.training import fit_values


ROOT = Path(__file__).resolve().parents[1] / "evidence" / "fetch"


class FetchTest(unittest.TestCase):
    def test_splits_and_token_encoding(self):
        used = set()
        for name in ("train", "dev", "neural", "critic"):
            data = fetch.load(ROOT, name)
            self.assertTrue(used.isdisjoint(data.fixtures))
            used.update(data.fixtures)
            self.assertEqual(data.features.dtype, np.float32)
            self.assertEqual(data.features.shape, (*data.tokens.shape, 20))
            self.assertEqual(data.symbols.dtype, np.int64)
            self.assertTrue((data.symbols[:, :8] < 16).all())
            self.assertTrue((data.symbols[:, 8:] >= 16).all())
            np.testing.assert_array_equal(data.features[:, :, :16].argmax(-1), data.tokens % 16)

    def test_decoder_and_physical_scores(self):
        data = fetch.load(ROOT, "train")
        np.testing.assert_array_equal(data.forecast(range(16)), data.full)
        np.testing.assert_array_equal(data.measure([])["action"], np.zeros(len(data.tokens), int))
        with self.assertRaises(ValueError):
            data.forecast([0, 0])
        with self.assertRaises(ValueError):
            data.forecast([-1, 3])
        ids = np.array([4, 9])
        stats = data.measure(ids)
        # Brute force one independent inventory and all success-failure comparisons.
        q = np.array([data.world[data.tokens[0, n] % 16 if n == 4 else 16,
                                 data.tokens[0, f] % 16 if f == 9 else 16]
                      for n in range(8) for f in range(8, 16)])
        y = data.outcomes[0]
        np.testing.assert_array_equal(q, data.forecast(ids)[0])
        self.assertEqual(stats["success"][0], y[np.argmax(q)])
        self.assertEqual(stats["regret"][0], y.max() - y[np.argmax(q)])
        gaps = q[y == 1, None] - q[None, y == 0]
        self.assertAlmostEqual(stats["rank"][0], ((gaps < 0) + .5 * (gaps == 0)).mean())
        self.assertAlmostEqual(stats["mse"][0], np.mean((q - y)**2))
        self.assertAlmostEqual(stats["imitation"][0], np.mean((q - data.full[0])**2))

    def test_all_ties_and_missing_rank_comparisons(self):
        y = np.array([[0, 1], [0, 0], [1, 1], [1, 0], [0, 1]])
        q = np.array([[2., 2.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]])
        np.testing.assert_array_equal(fetch._rank_error(q, y), [.5, 0, 0, 1, 0])

    def test_refit_all_value_policies(self):
        train = fetch.load(ROOT, "train")
        test = fetch.load(ROOT, "critic")
        config = json.loads((ROOT.parents[1] / "configs/values.json").read_text())
        lock = json.loads((ROOT / "critic_lock.json").read_text())
        tested = []
        with np.load(ROOT / "critic.npz") as archive:
            for key, policy in fit_values(train, config):
                with self.subTest(policy=key):
                    ids = policy.select(test.symbols)
                    memory = np.take_along_axis(test.tokens, ids, axis=1)
                    np.testing.assert_array_equal(memory, archive[key + "_memory"])
                    np.testing.assert_array_equal(test.measure(ids)["action"], archive[key + "_action"])
                    tested.append(key)
        self.assertCountEqual(tested, lock["methods"])

    def test_fetch_controls(self):
        test = fetch.load(ROOT, "critic")
        scores = fetch_controls.evaluate(test)
        self.assertEqual(scores["dp"].sum(), 6170)
        self.assertEqual(scores["peak"].sum(), 6236)
        self.assertTrue((scores["recent"] == scores["empty"]).all())
        self.assertTrue((fetch_controls.select(test, "fifo") == [14, 15]).all())

    def test_verification_and_paired_bootstrap(self):
        scores = fetch.verify(ROOT)
        self.assertEqual(sum(r["commands_checked"] for r in scores.values()), 835584)
        self.assertEqual(sum(r["contrasts_checked"] for r in scores.values()), 198)
        with np.load(ROOT / "critic.npz") as d:
            y = d["y"]
            def score(tag):
                return y[np.arange(len(y)), d[tag + "_action"]]
            left = score("future_regret")
            right = np.stack([score(f"warm_imitation_{s}") for s in (17, 29, 43)])
            stats = fetch.paired(left, right)
        expected = scores["critic"]["primary"]["future_regret - warm_imitation"]
        self.assertEqual(left.sum(), 6040)
        for k in ("delta", "low", "high"):
            self.assertAlmostEqual(stats[k], expected[k])
