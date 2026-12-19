import unittest

import numpy as np

from retention.environments.forecasts import Forecasts
from retention.training import fit_networks, fit_values


def split(seed, count, steps):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, steps, 4))
    observed = rng.normal(size=(count, 2, 3))
    full = rng.normal(size=observed.shape)
    predictions = np.full((count, steps, steps, 2, 3), np.nan)
    for i in range(steps):
        for j in range(i + 1, steps):
            predictions[:, i, j] = x[:, [i, j], :3]
    return dict(features=x, forecasts=predictions, observed=observed, full=full,
                symbols=(x[..., 0] > 0).astype(int), alphabet_size=np.array(2))


class ForecastTests(unittest.TestCase):
    def test_terminal_targets_and_callback(self):
        for steps in (3, 7):
            with self.subTest(steps=steps):
                args = split(1, 5, steps)
                dense = Forecasts(**args)
                table = args.pop("forecasts")
                visited = []

                def predict(i, j):
                    visited.append((i, j))
                    return table[:, i, j]

                lazy = Forecasts(**args, forecasts=predict)
                self.assertEqual(visited, [])
                for objective, target in [("mse", args["observed"]), ("imitation", args["full"])]:
                    c = dense.costs(objective)
                    np.testing.assert_equal(c, lazy.costs(objective))
                    self.assertEqual(len(visited), steps * (steps - 1) // 2)
                    self.assertTrue(all(i < j for i, j in visited))
                    self.assertTrue(np.all(np.tril(c) == 0))
                    np.testing.assert_allclose(c[:, 0, 1], ((table[:, 0, 1] - target)**2).mean((1, 2)))
                    visited.clear()
                ids = np.array([[0, 2], [1, 2], [0, 1], [0, 2], [1, 2]])
                scores = lazy.measure(ids)
                self.assertEqual(len(visited), 3)
                pred = table[np.arange(5), ids[:, 0], ids[:, 1]]
                np.testing.assert_allclose(scores["mse_by_horizon"], ((pred-args["observed"])**2).mean(-1))
                for k in ("mse", "imitation"):
                    np.testing.assert_allclose(scores[k], dense.costs(k)[np.arange(5), ids[:, 0], ids[:, 1]])
                np.testing.assert_allclose(dense.measure([0, 1])["mse"], dense.costs("mse")[:, 0, 1])

    def test_two_splits_with_shared_policy_interfaces(self):
        from retention.methods.neural import greedy

        cfg = dict(starts=["warm", "cold"], epochs=1, optimizer=dict(width=8, batch_size=4),
                   initialization=dict(mode="ce", objective="mse", epochs=1),
                   arms={"observed": dict(mode="exact", objective="mse"),
                         "copy": dict(mode="imitation", objective="imitation"),
                         "sample": dict(mode="sampled", objective="mse", paths=2)})
        train = Forecasts(**split(2, 8, 5))
        test = Forecasts(**split(3, 3, 5))
        fitted = dict(fit_networks(train, cfg, seed=1))
        self.assertEqual(set(fitted), {"base", "warm_observed", "warm_copy", "warm_sample",
                                       "cold_observed", "cold_copy", "cold_sample"})
        for name, run in fitted.items():
            ids = greedy(run.policy, test.features).numpy()
            actual = test.measure(ids)["mse"]
            self.assertEqual(actual.shape, (3,))
            self.assertTrue(np.isfinite(actual).all())
            if name.startswith("warm"):
                self.assertEqual(run.stats["initial_sha256"], fitted["base"].stats["final_sha256"])
        values = dict(objectives=["imitation", "mse"], continuations={"future": dict(continuation="greedy")})
        policies = dict(fit_values(train, values))
        self.assertEqual(set(policies), {"future_imitation", "future_mse"})
        for policy in policies.values():
            self.assertEqual(test.measure(policy.select(test.symbols))["mse"].shape, (3,))

    def test_invalid_dimensions_and_unavailable_targets(self):
        args = split(1, 4, 5)
        for field, value in [("observed", np.zeros((4, 0, 3))), ("observed", np.zeros((4, 2, 0))),
                             ("features", np.zeros((4, 2, 4))), ("full", np.zeros((3, 2, 3))),
                             ("forecasts", np.zeros((4, 5, 5, 2, 1))), ("symbols", np.zeros((4, 4))),
                             ("symbols", np.full((4, 5), 2))]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                Forecasts(**{**args, field: value})
        data = Forecasts(args["features"], args["forecasts"], args["observed"])
        self.assertEqual(set(data.measure([0, 3])), {"mse", "mse_by_horizon"})
        with self.assertRaisesRegex(ValueError, "full-history"):
            data.costs("imitation")
        with self.assertRaises(ValueError):
            data.costs("regret")
        with self.assertRaisesRegex(ValueError, "symbol"):
            list(fit_values(data, dict(objectives=["mse"], continuations={})))
        for ids in ([0, 0], [2, 1], [-1, 3], [0, 5], [1.0, 2.0], [[0, 3]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                data.measure(ids)
        broken = Forecasts(args["features"], lambda i, j: np.zeros((4, 1)), args["observed"])
        with self.assertRaisesRegex(ValueError, "pair forecasts"):
            broken.costs("mse")
