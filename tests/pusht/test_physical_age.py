"""Synthetic tests of physical history access clocks, states and grouped action scores."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate import physical_age as p


def trajectory(t=200):
    rng = np.random.default_rng(t)
    poses = rng.normal(scale=[1., 1., .04], size=(t+1, 3)).cumsum(0)+[200., 210., .5]
    return dict(observed=poses, commands=rng.normal(200., 30., size=(t, 2)))


class AgeTests(unittest.TestCase):
    def test_clocks_and_invalid_sequences(self):
        a, b = trajectory(85), trajectory(219)
        clocks, ranges = p.clocks([a]*768+[b]*192)
        self.assertEqual(ranges["gap_80"], dict(train=[1, 1], development=[135, 135]))
        for d in p.GAPS:
            np.testing.assert_array_equal(clocks[f"gap_{d}"]+d+4, clocks["query"])
        np.testing.assert_array_equal(clocks["first_pose"], 0)
        with self.assertRaises(ValueError):
            p.freeze(trajectory(84))
        with self.assertRaises(ValueError):
            p.freeze(dict(observed=a["observed"], commands=a["commands"][:-1]))
        with self.assertRaises(ValueError):
            p.clocks([a]*959)

    def test_intermediate_registers_and_original_features(self):
        row = trajectory()
        states = p.freeze(row)
        self.assertEqual(set(states), set(p.ARMS))
        self.assertEqual(states["first_pose"].nbytes, 32)
        np.testing.assert_array_equal(states["first_pose"][:3], row["observed"][0].astype(np.float16))
        np.testing.assert_array_equal(states["first_pose"][3:], 0.)
        for d in p.GAPS:
            state = states[f"gap_{d}"]
            truncated = {k: x[:len(x)-d] for k, x in row.items()}
            np.testing.assert_array_equal(state, p.st.streamed(truncated["observed"], truncated["commands"], True))
            self.assertEqual(state.dtype, np.float16)
            self.assertEqual(p.context(row, state).shape, (40,))
        np.testing.assert_allclose(p.context(row, states["gap_0"]), p.st.inputs(row, "half"), atol=1.e-10, rtol=0.)

    def test_dropped_transitions_are_inaccessible(self):
        row = trajectory()
        initial = p.freeze(row)
        for d in p.GAPS:
            key = f"gap_{d}"
            end = len(row["commands"])-4-d
            changed = {k: x.copy() for k, x in row.items()}
            changed["observed"][end+1:-4, 0] += 10.
            changed["commands"][end:-4, 0] += 10.
            state = p.freeze(changed)[key]
            np.testing.assert_array_equal(state, initial[key])
            np.testing.assert_array_equal(p.context(changed, state), p.context(row, initial[key]))
            changed["observed"][end, 0] += 10.
            self.assertFalse(np.array_equal(p.freeze(changed)[key], initial[key]))
        row["observed"][-1, 0] += 5.
        row["commands"][-1, 1] += 5.
        for key, x in p.freeze(row).items():
            np.testing.assert_array_equal(x, initial[key])

    def test_paired_families_and_sign(self):
        labels = np.zeros((192, 16, 5))
        labels[:, 0] = 1.
        actions = {k: np.zeros((3, 192, 5), dtype=np.int64) for k in ("recent", "full", *p.ARMS)}
        actions["gap_80"][:, :6] = 1
        actions["first_pose"][:, :12] = 1
        result = p.report(actions, labels, labels.max(1))
        primary = result["primary_80_minus_0"]
        self.assertEqual(primary["by_seed"], [-1/32]*3)
        self.assertEqual(primary["by_family"], [-1.]+[0.]*31)
        self.assertEqual(primary["interval"], p.q.bootstrap(np.r_[-1., np.zeros(31)]))
        self.assertEqual(result["gap_80_minus_first_pose"]["interval"][0], 1/32)
        self.assertEqual(result["arms"]["gap_80"]["disagreement_vs_zero_gap"]["interval"][0], 1/32)
        with self.assertRaises(ValueError):
            p.report(actions, labels, np.zeros((192, 5)))

    def test_mismatched_zero_gap_refit_blocks_later_models(self):
        row = trajectory()
        state = p.freeze(row)
        archived = np.zeros((3, 192, 5), dtype=np.int64)
        with patch.object(p, "freeze", return_value=state), patch.object(p.st, "streamed", return_value=state["gap_0"]), \
                patch.object(p.st, "inputs", return_value=np.zeros(40)), patch.object(p, "context", return_value=np.zeros(40)), \
                patch.object(p.e4, "train", return_value=(archived+1, [])) as fit:
            with self.assertRaises(AssertionError):
                p.fit([row]*960, None, {"gap_0": archived})
            self.assertEqual(fit.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
