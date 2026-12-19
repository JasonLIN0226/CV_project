"""Synthetic E4 checks without fitting models or opening physical replay data."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate import physical_budget as b


def example(n=161):
    rng = np.random.default_rng(812)
    poses = rng.normal(size=(n+4, 3)).cumsum(0)
    return dict(observed=poses, commands=rng.uniform(100., 400., size=(n+3, 2)))


class BudgetTests(unittest.TestCase):
    def test_causal_records_and_archived_features(self):
        row = example()
        changed = {k: x.copy() for k, x in row.items()}
        for x in changed.values():
            x[-4:] += 100
        for n in (1, 2, 4, 8):
            for rule in ("fifo", "fixed", "coverage") if n < 8 else ("fifo",):
                with self.subTest(n=n, rule=rule):
                    buf = b.records(row, rule, n)
                    self.assertEqual(buf.nbytes, n*24)
                    np.testing.assert_array_equal(buf, b.records(changed, rule, n))
                    times = buf[:, -1].astype(int)
                    np.testing.assert_array_equal(buf[:, :3], row["observed"][times].astype(np.float32))
                    if n <= 2:
                        old = "double_"+rule if n == 2 else "fixed0" if rule == "fixed" else rule
                        np.testing.assert_allclose(b.record_features(row, buf), b.st.recorded(row, old, None),
                                                   rtol=0, atol=1e-10)
        for rule, expected in (("fixed", [0, 19, 40, 80]), ("coverage", [0, 32, 64, 128]),
                               ("fifo", [157, 158, 159, 160])):
            np.testing.assert_array_equal(b.records(row, rule, 4)[:, 5], expected)
        with self.assertRaises(ValueError):
            b.records(example(80), "fixed", 4)

    def test_rounding_and_packing(self):
        rng = np.random.default_rng(732)
        x = rng.normal(size=(9, 63, 16))
        x[:, :, 3] = 0.
        prefix = x[:7].cumsum(1)
        low, high = np.minimum(prefix.min((0, 1)), 0), np.maximum(prefix.max((0, 1)), 0)
        for bits in b.HYBRID.values():
            final, book = b.mixed_stream(x, bits, low, high)
            self.assertEqual(book["parameter_bytes"], 256)
            for sl, precision in zip((slice(0, 8), slice(8, 16)), bits):
                expected, _ = b.e4.stream(x[:, :, sl], 8, precision, low[sl], high[sl])
                np.testing.assert_array_equal(final[:, sl], expected)
            x2 = x.copy()
            x2[-1] *= 10
            other, other_book = b.mixed_stream(x2, bits, low, high)
            self.assertEqual(book, other_book)
            np.testing.assert_array_equal(final[:-1], other[:-1])

    def test_station_factorization_and_record_budgets(self):
        rng = np.random.default_rng(17)
        empty, stored = rng.integers(0, 16, (2, 3, 192, 5))
        choices, sizes = dict(recent=empty), {}
        with patch.object(b.e4, "train", return_value=(stored, [])):
            b.fit_records([example()], None, choices, sizes, {})
        for slots in (1, 2, 4, 8):
            self.assertEqual(sizes[f"global_fifo_{slots}"], 24*slots)
            ids = choices[f"global_fifo_{slots}"]
            np.testing.assert_array_equal(ids.reshape(3, 16, 2, 6, 5)[:, :, 0],
                                          empty.reshape(3, 16, 2, 6, 5)[:, :, 0])
            np.testing.assert_array_equal(ids.reshape(3, 16, 2, 6, 5)[:, :, 1],
                                          stored.reshape(3, 16, 2, 6, 5)[:, :, 1])
        for rule in ("fifo", "coverage", "fixed"):
            self.assertEqual(sizes[f"{rule}_1_A"], 24)
            self.assertEqual(sizes[f"{rule}_1_B"], 24)
            for n in (1, 2, 4):
                self.assertEqual(sizes[f"{rule}_{n}"], 48*n)
        y = rng.integers(0, 2, (192, 16, 5)).astype(float)
        scores = b.evaluate(choices["coverage_1_A"], y)
        grouped = b.st.paired(scores)
        product = np.stack([(grouped[:, 0, i] + grouped[:, 1, j])/2 for i in range(6) for j in range(6)], 1)
        np.testing.assert_array_equal(b.paired(scores), b.q.bootstrap(product))

    def test_strict_margin_and_lower_budget_witness(self):
        ceiling = np.ones((192, 5))
        recent = np.zeros((192, 5, 3))
        equal = np.ones_like(recent)
        equal.ravel()[:288] = 0
        beyond = equal.copy()
        beyond.ravel()[0] = 1
        scores = dict(recent=recent, small=equal, medium=beyond, large=equal)
        sizes = dict(recent=0, small=24, medium=32, large=96)
        out = b.screen(scores, sizes, ceiling)
        self.assertFalse(out["budgets"][24]["stop_selector"])
        self.assertNotIn("medium", out["budgets"][24]["legal"])
        for cap in (48, 96, 192):
            self.assertEqual(out["budgets"][cap]["best"], "medium")
            self.assertTrue(out["budgets"][cap]["stop_selector"])
        np.testing.assert_allclose(out["controls"]["medium"]["ceiling_minus_control"],
                                   b.q.bootstrap((1-beyond).reshape(16, -1)))
        with self.assertRaises(ValueError):
            b.screen(scores, sizes, np.zeros_like(ceiling))

    def test_common_action_set(self):
        ids = np.zeros((3, 192, 5), dtype=np.int64)
        labels = np.ones((192, 16, 5))
        ids[0, 0, 0] = 16
        with self.assertRaises(ValueError):
            b.evaluate(ids, labels)
        with self.assertRaises(ValueError):
            b.evaluate(ids*0, labels[:, :15])

    def test_archived_controls_checked_before_new_formats(self):
        rows = [example(), example(127)]
        labels = np.ones((960, 16, 5))
        ids = np.zeros((3, 192, 5), dtype=int)
        choices = dict(half16=ids)
        deltas = np.stack([np.pad(b.e4.increments(r), ((0, 165-len(r["observed"])), (0, 0))) for r in rows])
        prefix = deltas.cumsum(1)
        low, high = np.minimum(prefix.min((0, 1)), 0), np.maximum(prefix.max((0, 1)), 0)
        books, refs = {}, {}
        for name, (width, bits) in b.e4.FORMATS.items():
            _, books[name] = b.e4.stream(deltas, width, bits, low, high)
            refs[name] = dict(peak_bytes=2*width*bits//8, outcomes_model_calls=1, success=[1]*3,
                              by_seed=[1]*3, ceiling_minus_control=[0]*3)
        archive = dict(codebooks=books, results={"2": dict(late_target=refs)})
        with patch.object(b.e4, "train", return_value=(ids, [])):
            _, sizes = b.responses(rows, labels, choices, np.ones((192, 5)), archive, {})
        self.assertEqual([sizes[k] for k in b.HYBRID], [24, 24])
        refs["byte16"]["by_seed"][2] = .99
        with patch.object(b.e4, "train", return_value=(ids, [])) as fit:
            with self.assertRaises(AssertionError):
                b.responses(rows, labels, choices, np.ones((192, 5)), archive, {})
        self.assertEqual(fit.call_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
