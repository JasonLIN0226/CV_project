"""CPU checks of physical response coding, training isolation and paired contrasts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate import physical_budget_precision as p


class PrecisionTests(unittest.TestCase):
    def test_every_six_bit_value_and_boundary(self):
        x = ((np.arange(64)[:, None] + np.arange(16)[None, :]*7) % 64).astype(np.uint8)
        packed = p.pack6(x)
        expected = np.packbits(np.unpackbits(x[:, :, None], axis=2)[:, :, 2:].reshape(64, -1), axis=1)
        np.testing.assert_array_equal(packed, expected)
        self.assertEqual(packed.nbytes, 64*12)
        np.testing.assert_array_equal(p.unpack6(packed), x)
        with self.assertRaises(ValueError):
            p.pack6(x+1)
        with self.assertRaises(ValueError):
            p.unpack6(packed[:, :-1])

    def test_round_each_transition_and_clip(self):
        data = np.zeros((2, 8, 16))
        data[0] = .45
        data[1, 0] = 99
        data[1, 1] = -1
        data[1, 2, 0] = -80
        low, high = np.zeros(16), np.full(16, 63.)
        z, book = p.stream(data, low, high, np.arange(16), 6)
        np.testing.assert_array_equal(z[0], np.zeros(16))
        np.testing.assert_array_equal(z[1], [0]+[62]*15)
        self.assertEqual(book["calibration_bytes"], 256)
        data[0, 3, 4] = np.inf
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            p.stream(data, low, high, np.arange(16), 6)

    def test_training_importance_and_required_coordinates(self):
        importance = np.tile(np.arange(16, dtype=float), (3, 1))
        ix = p.choose_mask(importance)
        self.assertEqual(ix.nbytes, 12)
        np.testing.assert_array_equal(ix, [0, 1, 2, *range(7, 16)])
        np.testing.assert_array_equal(p.choose_mask(importance*0), [*range(11), 15])
        with self.assertRaisesRegex(ValueError, "denominator"):
            p.stream(np.zeros((1, 3, 16)), np.zeros(16), np.ones(16), np.arange(12), 8)
        with self.assertRaisesRegex(ValueError, "768 factual training"):
            p.select([None]*960, np.ones((960, 16, 5)))

    def test_byte_control_subset_and_normalization(self):
        rng = np.random.default_rng(1975)
        indices = p.choose_mask(np.tile(np.arange(16, dtype=float), (3, 1)))
        data = rng.normal(size=(7, 40, 16))
        data[:, :, 15] = abs(data[:, :, 15])
        low = np.minimum(data.cumsum(1).min((0, 1)), 0)
        high = np.maximum(data.cumsum(1).max((0, 1)), 0)
        z, book = p.stream(data, low, high, indices, 8)
        wide, _ = p.e4.stream(data, 16, 8, low, high)
        np.testing.assert_array_equal(z, wide[:, indices])
        self.assertEqual([book["mask_bytes"], book["calibration_bytes"]], [12, 192])
        rows = [dict(observed=rng.normal(size=(14, 3)), commands=rng.normal(size=(13, 2))) for _ in data]
        x = p.features(rows, z, indices)
        reference = np.stack([p.e4.features(r, state) for r, state in zip(rows, wide)])
        np.testing.assert_array_equal(x, np.hstack([reference[:, :-16], reference[:, -16:][:, indices]]))
        data[:, :, 4] = np.nan
        np.testing.assert_array_equal(p.stream(data, low, high, indices, 8)[0], z)

    def test_training_only_and_frozen_mask(self):
        rng = np.random.default_rng(17)
        rows = [dict(observed=rng.normal(size=(10, 3)), commands=rng.normal(size=(9, 2)))
                for _ in range(768)]
        labels = rng.integers(0, 2, size=(768, 16, 5)).astype(float)
        with patch.object(p.e4, "ExtraTreesRegressor") as factory:
            factory.return_value.feature_importances_ = np.r_[np.ones(24), np.arange(16)]
            low, high, mask, expected, _, _ = p.select(rows, labels)
            self.assertEqual(factory.return_value.fit.call_count, 3)
            for args, _ in factory.return_value.fit.call_args_list:
                self.assertEqual(args[0].shape, (768, 40))
                np.testing.assert_array_equal(args[1], labels.reshape(768, -1))
        changed = [dict(observed=r["observed"].copy(), commands=r["commands"].copy()) for r in rows]
        for r in changed:
            r["observed"][-4:] += 100
            r["commands"][-4:] += 100
        z, _ = p.stream(p.increments(changed), low, high, mask, 8)
        np.testing.assert_array_equal(z, expected)

    def test_gate_excludes_32_bytes_and_uses_paired_intervals(self):
        ceiling = np.ones((192, 5))
        x = np.ones((192, 5, 3))
        x.ravel()[:288] = 0
        scores = dict(recent=x*0, byte_tail=x.copy(), byte_head=x*0, byte16=np.ones_like(x),
                      six_bit=x.copy(), selected12=x.copy())
        first = p.compare(scores, ceiling)
        self.assertFalse(first["budget_24"]["stop_selector"])
        self.assertNotIn("byte16", first["budget_24"]["legal"])
        np.testing.assert_allclose(first["new_minus_control"]["six_bit"]["byte16"]["paired"],
                                   p.q.bootstrap((x-1).reshape(16, -1)))
        scores["selected12"].ravel()[0] = 1
        second = p.compare(scores, ceiling)
        self.assertTrue(second["budget_24"]["stop_selector"])
        self.assertEqual(second["budget_24"]["best"], "selected12")
        self.assertEqual(second["new_minus_control"]["selected12"]["six_bit"]["paired"][0], 1/x.size)
        json.dumps(second, allow_nan=False)

    def test_prior_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(work=Path(temp))
            source = args.work / "choices.npz"
            labels = np.ones((192, 16, 5))
            ceiling = labels.max(1)
            sizes = dict(recent=0, byte_tail=24, byte16=32)
            ids = np.zeros((3, 192, 5), dtype=np.int64)
            np.savez(source, **{k: ids for k in sizes})
            checked = p.b.screen({k: p.b.evaluate(ids, labels) for k in sizes}, sizes, ceiling)
            prior = dict(anchors={}, seeds=p.st.SEEDS, model_calls=1, choice_file=source.name,
                         choices=p.q.sha(source), **json.loads(json.dumps(checked)))
            self.assertEqual(set(p.previous(args, prior, labels, ceiling, {})), set(sizes))
            prior["controls"]["byte_tail"]["by_seed"][0] = 0
            with self.assertRaisesRegex(ValueError, "failed to reproduce"):
                p.previous(args, prior, labels, ceiling, {})
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed archived choices"):
                p.previous(args, prior, labels, ceiling, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
