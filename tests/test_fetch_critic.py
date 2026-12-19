import itertools
import unittest
from collections import defaultdict
import numpy as np
from scripts.train_scorer.fetch_critic import deploy, fit


class TestFutureFit(unittest.TestCase):
    def test_replay_own_continuation(self):
        rng = np.random.default_rng(33)
        x = (np.arange(6)*16+rng.integers(0,3,(11,6))).astype('uint8')
        cost = rng.random((11,6,6))
        for fixed, kl in [(True,0.), (False,0.), (False,.07)]:
            v, counts = fit(x,cost,fixed=fixed,kl=kl)
            def key(r,a,b):
                return int(x[r,a])%16,int(x[r,b])%16
            def objective(r,j,a,b):
                if fixed or j==5:
                    return cost[r,a,b]
                pairs = [(b,j+1),(a,j+1),(a,b)]
                q = np.array([v[j-1][key(r,*p)] for p in pairs])
                if not kl:
                    return objective(r,j+1,*pairs[np.argmin(q)])
                probs = np.exp(-(q-q.min())/kl)
                probs /= probs.sum()
                return sum(p*(objective(r,j+1,*pair)+kl*np.log(3*p)) for p,pair in zip(probs,pairs))
            for j in range(2,6):
                expected = defaultdict(list)
                for r in range(len(x)):
                    for a,b in itertools.combinations(range(j+1),2):
                        expected[key(r,a,b)].append(objective(r,j,a,b))
                for k, targets in expected.items():
                    self.assertEqual(counts[j-2][k],len(targets))
                    self.assertAlmostEqual(v[j-2][k],np.mean(targets),places=12)
            self.assertEqual(deploy(x,v).dtype,np.uint8)

    def test_all_ties_drop_oldest_and_prefix_causality(self):
        x = (np.arange(16)*16 + np.arange(16)).astype('uint8')[None,:]
        q, _ = fit(x,np.ones((1,16,16)))
        for end in range(3,17):
            np.testing.assert_array_equal(deploy(x[:,:end], q),x[:,end-2:end])
        self.assertEqual(q.shape,(14,32,32))
