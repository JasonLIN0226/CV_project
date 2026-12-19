import itertools
import unittest
import numpy as np
from retention.methods.value import fit


class ValueTests(unittest.TestCase):
    def test_recursive_targets_against_explicit_continuation(self):
        rng = np.random.default_rng(33)
        x = rng.integers(0, 3, (11, 6))
        cost = rng.random((11, 6, 6))
        for mode, fraction in [("fixed", 0), ("greedy", 0), ("soft", .05)]:
            policy = fit(x, cost, continuation=mode, kl_fraction=fraction)
            kl = fraction * cost[:, *np.triu_indices(6, 1)].std()

            def simulate(row, step, a, b):
                if mode == "fixed" or step == 5:
                    return cost[row, a, b]
                choices = [(b, step+1), (a, step+1), (a, b)]
                q = np.array([policy.values[step-1, x[row, i], x[row, j]] for i, j in choices])
                if not kl:
                    return simulate(row, step+1, *choices[np.argmin(q)])
                probs = np.exp(-(q - q.min()) / kl)
                probs /= probs.sum()
                return sum(p*(simulate(row, step+1, *pair) + kl*np.log(3*p))
                           for p, pair in zip(probs, choices))

            for step, table in enumerate(policy.values, 2):
                expected = {}
                for row, seq in enumerate(x):
                    for a,b in itertools.combinations(range(step+1), 2):
                        expected.setdefault((seq[a],seq[b]), []).append(simulate(row,step,a,b))
                for cell, returns in expected.items():
                    self.assertAlmostEqual(table[cell], np.mean(returns))

    def test_ties_and_empty_cells(self):
        symbols = np.array([[0, 1, 0, 0]])
        policy = fit(symbols, np.ones((1,4,4)), alphabet=3)
        np.testing.assert_array_equal(policy.select(symbols), [[2,3]])
        np.testing.assert_array_equal(policy.write([2,2,2], 3), [1,2])
        with self.assertRaises(ValueError):
            policy.select([[0, 3, 1]])
