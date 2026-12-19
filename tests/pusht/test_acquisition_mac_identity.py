"""Synthetic CPU tests of the all-clock forecast error identity and paired replay."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.aggregate_results import acquisition_mac_identity as m


class IdentityTests(unittest.TestCase):
    def test_nonorthogonal_basis_matches_dense_forecasts(self):
        g = torch.Generator().manual_seed(1729)
        normal = lambda *shape: torch.randn(shape, dtype=torch.float64, generator=g)
        basis, offset = normal(41, 5), normal(2, 41)
        r, i, t = normal(3, 8, 2, 5)
        target = normal(8, 2, 41)
        diff = target-offset
        values, audit = m.identity(r, i, t, diff @ basis, diff.square().sum(-1), basis.T @ basis, basis)
        rd, id_, td = [x @ basis.T + offset for x in (r, i, t)]
        reference = m.T.H.I.identity(rd, id_, td, target)
        for k in reference.keys() & values.keys():
            torch.testing.assert_close(values[k], reference[k], rtol=0, atol=1e-11)
        torch.testing.assert_close(values["forecast_distance"], (rd-id_).square().mean(-1))
        torch.testing.assert_close(values["real_to_target"], (rd-target).square().mean(-1))
        self.assertLess(max(audit.values()), 1e-11)
        with self.assertRaises(AssertionError):
            m.identity(r, i, t, diff @ basis, diff.square().sum(-1), torch.eye(5).double(), basis)

    def test_signed_residual_can_reverse_the_distance_ranking(self):
        basis = torch.eye(1).double()
        r = torch.ones(1, 2, 1).double()
        values, _ = m.identity(r, r*0, r*0, r, r[:, :, 0], basis, basis)
        self.assertTrue((values["delta_imitation"] == 1).all())
        self.assertTrue((values["cross"] == -2).all())
        self.assertTrue((values["delta_real"] == -1).all())

    def test_history_is_post_deletion_and_early_queries_are_episode_weighted(self):
        q = torch.tensor([m.FIRST+1, m.FIRST+3])
        d = dict(q=q, actions=torch.randn(2, int(q.max())+12, 2), p=torch.randn(2, int(q.max())+1, 128))
        drop_first = lambda x: torch.zeros(x.shape[:2])
        path = m.trace(d, drop_first, [[2, 3], [4, 5]])
        torch.testing.assert_close(path[0, :2], torch.tensor([[1, 2], [2, 3]]))
        torch.testing.assert_close(path[1], torch.tensor([[1, 2], [2, 3], [3, 4], [4, 5]]))
        with self.assertRaises(AssertionError):
            m.trace(d, drop_first, [[1, 2], [4, 5]])
        scores = torch.tensor([[2., 4., 99., 99.], [1., 2., 6., 7.]])[:, :, None].expand(-1, -1, 2)
        panels = m.collapse(scores, q)
        np.testing.assert_allclose(panels["early"], [[2, 2], [3, 3]])
        np.testing.assert_allclose(panels["mixed"], [[3, 3], [5, 5]])
        np.testing.assert_allclose(panels["terminal"], [[4, 4], [7, 7]])

    def test_episode_check_rejects_equal_average_after_permutation(self):
        values = {p: np.array([[1., 3.], [2., 4.]]) for p in m.PANELS}
        data = {k: values for k in ("real_to_target", "imitation_to_target")}
        reports = {arm: {p: [2., 3.] for p in m.PANELS} for arm in m.T.ARMS}
        m.check_scores(data, reports)
        reports[m.R.IMIT]["mixed"].reverse()
        with self.assertRaises(AssertionError):
            m.check_scores(data, reports)

    def test_seed_and_family_pairing(self):
        groups = [f"f{31-j%32:02d}" for j in range(96)]
        packs = []
        for seed in (0, 1, 2):
            x = np.array([[seed+int(g[1:]), seed+int(g[1:])+2] for g in groups])
            packs.append({k: {p: x for p in m.PANELS} for k in m.NAMES})
        names, stats = m.summarize(packs, groups)
        self.assertEqual(names, sorted(set(groups)))
        item = stats["mixed"]["cross"]
        np.testing.assert_allclose(item["by_family"], np.arange(32)+2)
        np.testing.assert_allclose(item["by_seed"], [16.5, 17.5, 18.5])
        draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
        np.testing.assert_allclose([item["lo"], item["hi"]], np.percentile(draws.mean(1)+2, [2.5, 97.5]))

    def test_incomplete_pairs_do_not_open_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(m.T, "OUT", Path(temp)), \
                patch.object(m.R, "aggregate") as aggregate:
            with self.assertRaises(ValueError):
                m.completed("v5c", [43])
            (Path(temp) / "summary_v5c_2.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                m.completed("v5c", [29, 43])
            aggregate.assert_not_called()


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
