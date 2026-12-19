from itertools import combinations
import unittest

import numpy as np
import torch

from scripts.evaluate import lewm_pairs as study


def add_slots(ctx, memory):
    z, valid = memory
    return (z[..., :-1] * valid[..., None]).sum(1)


class TestPairs(unittest.TestCase):
    def setUp(self):
        q = torch.full((96,), 50)
        x = torch.zeros(96, 51, 192)
        k = torch.arange(96) % 3
        x[:, 3] = k[:, None].float()
        x[:, 1] = 4
        x[:, 42] = 12
        x[:, 11] = 35
        y = (4 + k + 8 * (k == 2))[:, None].expand(-1, 192).float()
        order = torch.tensor([3, 1, 42, 11]).repeat(96, 1)
        order[3:, 3] = -1
        self.data, self.raw, self.meta = study.pair_errors(
            add_slots, x, q, torch.zeros_like(y), torch.zeros_like(y), y, order, [0, 2])
        self.x, self.y, self.order = x, y, order

    def test_exhaustive_and_padding(self):
        self.assertEqual(self.meta['pairs'], 3 * 6 + 93 * 3)
        for i, row in enumerate(self.order):
            pairs = list(combinations(row[row >= 0].tolist(), 2))
            direct = np.array([float((self.x[i, j] + self.x[i, k] - self.y[i]).square().mean())
                               for j, k in pairs])
            archived = self.raw['pair_loss'][i]
            np.testing.assert_array_equal(archived[np.isfinite(archived)], direct)
            self.assertEqual(self.raw['fifo_ids'][i].tolist(), list(pairs[-1]))

    def test_different_oracles(self):
        self.assertEqual(self.raw['episode_ids'][:3].tolist(), [[3, 1], [3, 1], [3, 42]])
        self.assertEqual(self.raw['family_ids'][:3].tolist(), [[3, 1]] * 3)
        self.assertEqual(self.raw['fixed_ids'][:3].tolist(), [[3, 42]] * 3)
        self.assertTrue((self.data['episode'] == 0).all())
        self.assertAlmostEqual(float(self.data['family'][0].sum()), 64 / 3)

    def test_swaps_hold_recipient_times(self):
        errors = self.raw['episode_cross'][:, :3, 0]
        np.testing.assert_array_equal(errors, [[2, -1, -1], [1, 1, -2]])
        self.assertTrue(torch.equal(self.data['family'][:, 0], self.data['family_swap'][:, 0]))

    def test_ties_respect_offer_order(self):
        z = torch.zeros(96, 192)
        _, raw, _ = study.pair_errors(add_slots, self.x * 0, torch.full((96,), 50), z, z, z, self.order, [0, 2])
        for key in ('episode', 'family'):
            self.assertTrue((raw[key + '_selected'] == 0).all())
            self.assertEqual(raw[key + '_ids'][:3].tolist(), [[3, 1]] * 3)


if __name__ == '__main__':
    unittest.main()
