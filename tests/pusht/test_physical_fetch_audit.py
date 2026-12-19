"""Small deterministic replay checks independent of the simulator installation."""
import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_audit as A


class TestAudit(unittest.TestCase):
    def test_ties_and_impossible_goals(self):
        table=np.zeros((1,3,4,3),bool)
        table[0,0,0,0]=table[0,1,1,0]=True
        table[0,0,:2,1]=True
        table[0,2,1,1]=True
        result=A.ties(table)
        self.assertEqual(result["all_fail"],1)
        self.assertEqual(result["changed"],1)
        self.assertEqual(result["shared_with_success"],1)
        self.assertEqual(result["tied_successes"],1)
        self.assertEqual(result["failed_cases"],5)
        self.assertAlmostEqual(result["ceiling"][0],4/9)
        self.assertAlmostEqual(result["best_common"][0],1/3)

    def test_replay_is_distinct_and_covers_menu(self):
        for start in (s for v in A.SEEDS.values() for s in v.values()):
            ids=[]
            for seed in range(start,start+48):
                for j in range(6):
                    v=A.launch_id(seed,j)
                    self.assertNotEqual(v,(seed+j)%16)
                    ids.append(v)
            self.assertEqual(set(ids),set(range(16)))

    def test_causal_tie_favors_earliest_deletion(self):
        class Flat:
            def predict(self,x):
                return np.full((len(x),16,5),.5)
        stream=np.arange(24,dtype=np.uint8).reshape(3,8)
        for early,n in [(True,5),(False,1)]:
            decisions,mem,stats=A.reference(Flat(),stream,early)
            np.testing.assert_array_equal(decisions,np.zeros((3,5)))
            np.testing.assert_array_equal(mem,np.repeat(stream[:,-2:],n,axis=0))
            self.assertEqual(stats["ties"],3*n*6)

    def test_replay_independent_of_outcome_permutations(self):
        rng=np.random.default_rng(672)
        t=dict(sequence=np.stack([rng.permutation(16) for _ in range(4)]),
               dx=rng.uniform(-.1,.95,(4,6,16)),success=rng.random((4,6,16,5))>.5)
        x=A.tokens(t)
        np.testing.assert_array_equal(A.tokens(dict(t,success=~t["success"])),x)
        independent=A.Decoder(t)
        old=A.C.Model(t)
        for early in [False,True]:
            a,m,_=A.reference(independent,x,early)
            p,s=A.C.reference(old,x,early)
            np.testing.assert_array_equal(a,p)
            np.testing.assert_array_equal(m,s)

    def test_score_matches_categorical_action(self):
        y=np.zeros((12,16,5),bool)
        y[:6,1,0]=True
        y[6:,1,:]=True
        ids=np.ones((12,5),int)
        np.testing.assert_allclose(A.rates(y,ids),[.2,1.])
        for invalid in (-ids,16*ids,ids.astype(float),ids[:,:3]):
            with self.assertRaises(ValueError):
                A.rates(y,invalid)

    def test_interval_rejects_mispaired_groups(self):
        raw={"recent":np.array([0.,1.,.6]),"full":np.array([.1,.2,.7])}
        scores=A.C.summarize(raw)
        self.assertEqual(A.intervals(scores,raw),2)
        with self.assertRaises(AssertionError):
            A.intervals(scores,dict(raw,full=raw["full"][::-1]))


if __name__=="__main__":
    unittest.main()
