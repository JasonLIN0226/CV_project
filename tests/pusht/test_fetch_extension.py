import unittest

import numpy as np

from scripts.aggregate_results import fetch_extension as e
from scripts.aggregate_results import fetch_extension_bounds as ceilings
from scripts.aggregate_results import fetch_extension_transfer as transfer


class FetchExtensionChecks(unittest.TestCase):
    @staticmethod
    def artificial():
        rng = np.random.default_rng(82)
        out = dict(sequence=np.array([rng.permutation(16) for _ in range(4)]),
                   recent=np.zeros((4, 9, 6)), dx=rng.uniform(.1, .5, (4, 9, 16)),
                   end=rng.uniform(-.01, .01, (4, 9, 16, 6)),
                   success=rng.random((4, 9, 16, 15)) < .4)
        out['end'][..., 0] = out['dx']
        return out

    def test_schedule(self):
        ids = e.X.probe_ids(np.array([np.arange(16), np.arange(15, -1, -1)]))
        self.assertEqual(ids.tolist(), [[0, 2, 3, 4, 5, 6, 7, 8], list(range(15, 7, -1))])
        self.assertTrue(np.all(e.L.SPEEDS[ids] != e.X.AMPLITUDE))

    def test_encoding(self):
        data = self.artificial()
        x = e.writes(data, data)
        ids = e.X.probe_ids(data['sequence'])
        self.assertEqual(x.dtype, np.uint8)
        np.testing.assert_array_equal(x//16, ids.repeat(9, 0))
        bins = e.load.inputs(data, data, True)[0]
        np.testing.assert_array_equal(x%16, np.take_along_axis(bins, x//16, 1))
        probes = np.take_along_axis(data['end'], ids[:, None, :, None], 2)
        lookup = dict(probes=np.roll(probes, 3, axis=-1)[..., None, :], ids=ids, recent=data['recent'], sequence=data['sequence'])
        np.testing.assert_array_equal(x, e.writes(data, lookup))

    def test_no_actual_contact_in_writes(self):
        data = self.artificial()
        x = e.writes(data, data)
        with_contact = e.Decoder(data, data['success'], (True, .5, .5))
        without_contact = e.Decoder(data, data['success'], (True, .5, 0))
        np.testing.assert_array_equal(e.project(with_contact, x), e.project(without_contact, x))
        for goal in (False, True):
            pair = e.project(with_contact, x, goal)
            self.assertEqual(pair.nbytes, 2*len(pair))
            self.assertTrue((pair[:, 0] != pair[:, 1]).all())
            expected = x.repeat(15 if goal else 1, axis=0)
            self.assertTrue((pair[:, :, None] == expected[:, None]).any(2).all())

    def test_observational_equivalence(self):
        trace = np.zeros((9, 16, 26, 10))
        trace[:, :, :7, -1] = .3
        recent = np.zeros((9, 6))
        e.X.verify_taps(trace, recent)
        trace[3, :, 5, 3] += 1e-12
        with self.assertRaises(AssertionError):
            e.X.verify_taps(trace, recent)

    def test_posterior(self):
        cost = np.array([[0, 4, 9], [800, 804, 809]])
        p = e.posterior(cost)
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_allclose(p[0], p[1])

    def test_belief(self):
        data = self.artificial()
        model = e.Decoder(data, data['success'], (False, .5, 1.3))
        x = e.writes(data, data)
        b = e.Belief(model, x)
        states = b.retain(x[:2])
        self.assertEqual(states.nbytes, 4)
        np.testing.assert_array_equal(states[:1], b.retain(x[:1]))

    def test_tie_aware_state_gain(self):
        y = np.zeros((1, 9, 16, 15), bool)
        y[:, :3, 0], y[:, 3:6, 1] = True, True
        scores = e.load.factors(y)
        self.assertAlmostEqual(scores["track_gain"][0], 1/3)
        self.assertEqual(scores["track_no_common"][0], 1)
        y[:, 3:6, 0] = True
        scores = e.load.factors(y)
        self.assertAlmostEqual(scores["track_gain"][0], 0)
        self.assertEqual(scores["track_no_common"][0], 0)

    def test_shared_and_separate_indices(self):
        x = np.zeros((9,8), np.uint8)
        y = np.zeros((9,2,15), bool)
        y[:3,0,:] = True
        y[3:,1,:] = True
        first, _ = ceilings.bounds(y,x)
        self.assertAlmostEqual(first['schedule'][0], 2/3)
        self.assertAlmostEqual(first['history'][0], 2/3)
        self.assertAlmostEqual(first['state'][0], 1)
        x[:3,0] = 1
        second, _ = ceilings.bounds(y,x)
        self.assertAlmostEqual(second['history'][0], 1)

    def test_transfer_schedule(self):
        x = np.tile(np.arange(3)[:,None], (48*3,8)).astype(np.uint8)
        mixed, order = transfer.mix(x)
        grouped = mixed.reshape(48,3,3,8)
        np.testing.assert_array_equal(grouped[:,0], order)
        self.assertTrue(np.all(grouped == grouped[:,:1]))
        self.assertTrue(np.all(np.sort(order,axis=1) == np.arange(3)[None,:,None]))

    def test_transfer_marginalization(self):
        data = self.artificial()
        model = e.Decoder(data, data['success'], (False, .5, .5))
        cost = model.error.copy()
        transfer.marginalize(model)
        self.assertTrue(np.all(model.error[:,::3] == model.error[:,1::3]))
        weights = np.exp(-.5*cost.reshape(256,-1,3))
        np.testing.assert_allclose(np.exp(-.5*model.error[:,2::3]), weights.mean(2))

    def test_swap_distribution(self):
        y = np.zeros((48,3,3,16,15),bool)
        selected = np.zeros((48,3,3,3,15),int)
        for t in range(3):
            y[:,t,:,t] = True
            selected[:,t] = t
        self.assertTrue(transfer.score(selected,y).all())
        np.testing.assert_allclose(transfer.swap(selected,y), 1/3)


if __name__ == "__main__":
    unittest.main()
