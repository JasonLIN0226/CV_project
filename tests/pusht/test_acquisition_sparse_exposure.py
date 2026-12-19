"""Exact stochastic exposure tests restricted to synthetic inputs."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_exposure as E


def synthetic():
    torch.manual_seed(110)
    q = torch.tensor([9, 8, 10])
    d = dict(q=q, p=torch.randn(3, 11, E.A.RANK, dtype=torch.float64),
             actions=torch.randn(3, 22, 2, dtype=torch.float64))
    markers = [[2,3,4], [2,3,4], [3,4,5]]
    return E.F.R.Scorer(hidden=12).double().eval(), d, markers


@torch.no_grad()
def enumerate_paths(model, d, i, marks):
    result = np.zeros(3)
    def branch(t, memory, entered, probability):
        if t > d["q"][i]:
            hit = bool(set(memory) & set(marks))
            result[:] += probability * np.array([entered, hit, not hit])
            return
        pool = memory+[t-4]
        x = E.A.features(d, torch.tensor([i]), torch.tensor([t]), torch.tensor([pool]))
        probabilities = model(x)[0].softmax(-1).tolist()
        for j, p in enumerate(probabilities):
            after = pool[:j]+pool[j+1:]
            admitted = entered or bool(set(after) & set(marks))
            branch(t+1, after, admitted, p*probability)
    branch(6, [0,1], False, 1.)
    return result


class ExposureTest(unittest.TestCase):
    def test_complete_enumeration_matches_policy_only_dp(self):
        net, d, markers = synthetic()
        expected = np.stack([enumerate_paths(net, d, i, marks) for i,marks in enumerate(markers)])
        with patch.object(E.A.Reader, "forward", side_effect=AssertionError("Unexpected forecast")), \
                patch.object(E.A, "terminal_table", side_effect=AssertionError("Unexpected table")), \
                patch.object(E.X, "tables", side_effect=AssertionError("Unexpected table")):
            for chunk in (1, 2, 3):
                values, audit = E.occupancy(net, d, markers, chunk=chunk)
                actual = np.column_stack([values[k] for k in ("admission","hit","miss")])
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
                self.assertEqual(audit["world_model_calls"], 0)
                self.assertEqual(audit["direct_logit_checks"], 12)
                self.assertEqual(audit["pre_deletion_states"], 65)
                self.assertLess(audit["max_logit_error"], 1e-12)

    def test_uniform_deletions_and_no_future_inputs(self):
        net, d, markers = synthetic()
        for parameter in net.parameters():
            torch.nn.init.zeros_(parameter)
        result, _ = E.occupancy(net, d, markers)
        np.testing.assert_allclose(result["admission"], 1-1/27, rtol=0, atol=1e-12)
        self.assertLess(result["hit"][0], result["admission"][0])
        self.assertAlmostEqual(result["hit"][1], result["admission"][1])
        net, d, markers = synthetic()
        before, _ = E.occupancy(net, d, markers)
        for i, q in enumerate(d["q"].tolist()):
            d["actions"][i, q:] = 1000.
            d["p"][i, q+1:] = 1000.
        after, _ = E.occupancy(net, d, markers)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        with self.assertRaises(ValueError):
            E.occupancy(net, dict(**d, marker=markers), markers)

    def test_per_episode_probability_before_averaging_and_tiny_probabilities(self):
        for k in E.K_VALUES:
            p = np.array([0., 1., .5, 1e-25, 1.])
            q = np.array([1., 0., .5, 1., 1e-25])
            groups = E.group_probabilities(p, q, k)
            np.testing.assert_array_equal(groups["mixed"][:2], [0.,0.])
            np.testing.assert_array_equal(groups["none"][:2], [1.,0.])
            self.assertAlmostEqual(groups["mixed"][2], 1-2*.5**k)
            np.testing.assert_allclose(groups["mixed"][3:], k*1e-25, atol=0, rtol=1e-12)
            self.assertNotEqual(groups["none"][:2].mean(), q[:2].mean()**k)
            self.assertEqual(groups["constant"][:2].mean(), 1.)
        with self.assertRaises(ValueError):
            E.group_probabilities(np.array([.2]), np.array([.7]), 4)

    def test_greedy_checkpoint_alignment(self):
        model, d, _ = synthetic()
        rows = torch.arange(3)
        pools, terminal = E.X.W.rollout(d, rows, model)
        history = torch.cat([pools[:,1:,:2], terminal[:,None]], dim=1)
        history[torch.arange(6,11)[None] > d["q"][:,None]] = -1
        self.assertEqual(E.greedy_check(model, d, history), 12)
        history[0, 0, 0] = -1
        with self.assertRaises(ValueError):
            E.greedy_check(model, d, history)

    def test_family_weighting_and_paired_draws(self):
        groups = [str(i//3) for i in range(96)]
        ref = dict(ids=list(range(96)), families=groups)
        cells = {}
        for seed in E.S.SEEDS:
            p = np.tile([0.,1.,.5],32)
            rows = dict(hit=p.tolist(), miss=(1-p).tolist(), admission=np.ones(96).tolist())
            cells[seed] = dict(initial=rows, final=rows)
        draws = np.random.default_rng(123).integers(32, size=(50,32))
        result = E.report_version(cells, ref, draws)
        out = result["metrics"]
        self.assertAlmostEqual(out["initial"]["none_4"]["mean"], (1+.5**4)/3)
        self.assertAlmostEqual(out["final"]["hit_zero"]["mean"], 1/3)
        self.assertEqual(out["final_minus_initial"]["mixed_4"]["ci"], [0.,0.])
        json.dumps(result, allow_nan=False)
        self.assertIn("Mixed status", E.text_report(dict(results={"v5b":result})))

    def test_no_development_access_before_all_fits(self):
        with patch.object(Path, "is_file", return_value=False), patch.object(E.S, "completed") as development, \
                patch.object(E.S, "reference") as timing, patch.object(E.A, "load") as weights:
            with self.assertRaises(FileNotFoundError):
                E.analyze()
            development.assert_not_called()
            timing.assert_not_called()
            weights.assert_not_called()


if __name__ == "__main__":
    unittest.main()
