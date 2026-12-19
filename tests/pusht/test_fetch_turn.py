import unittest
import numpy as np
import torch
from scripts.aggregate_results import fetch_turn as T
from scripts.aggregate_results import fetch_turn_interventions as I
from scripts.aggregate_results import fetch_turn_controls as C


class TestTwoStage(unittest.TestCase):
    def test_earlier_commitment_and_later_disclosure(self):
        y=np.zeros((1,2,18,16,5),bool)
        for j in range(18):
            y[:,0,j,4*(j%2)]=True
            y[:,1,j,j%2]=True
        r=T.physics(y)
        self.assertEqual(r["common"]["mean"],.5)
        self.assertEqual(r["late_state"]["mean"],.75)
        self.assertEqual(r["state"]["mean"],1.)
        self.assertEqual(r["no_common_prefix"]["mean"],.5)
        y[:,:,:,15]=True
        self.assertEqual(T.physics(y)["state_gain"]["mean"],0.)

    def test_axis_swap(self):
        y=np.zeros((1,2,18,16,5),bool)
        a=np.zeros((1,2,18,5),int)
        for face in range(2):
            for j,world in enumerate(I.SETTINGS):
                a[:,face,j]=1+world[2-face]
                y[:,face,j,1+world[2-face]]=True
        r=I.metric(y,a)
        self.assertAlmostEqual(r["lateral_effect"][0],2/3)
        self.assertAlmostEqual(r["all_effect"][0],2/3)
        self.assertEqual(r["longitudinal_effect"][0],0.)
        self.assertEqual(r["surface_effect"][0],0.)
        np.testing.assert_array_equal(C.score(C.stack_outcomes(y),a.transpose(0,2,1,3).reshape(18,10)),True)

    def test_late_and_early_bounds(self):
        torch.set_num_threads(1)
        torch.manual_seed(439)
        rng=np.random.default_rng(124)
        ids=np.array([np.r_[rng.permutation(8)[:4],rng.permutation(8)[:4]+8] for _ in range(18)])
        x=(ids*16+rng.integers(0,16,ids.shape)).astype(np.uint8)
        y=rng.random((18,16,10))<.4
        model=C.Frozen(C.Outcomes().eval())
        act,mem=C.projection(model,x)
        self.assertEqual(model.calls,25*18)
        self.assertEqual(mem.nbytes,18*2)
        self.assertTrue((mem[:,:,None]==x[:,None,:]).any(2).all())
        early,advance=C.projection(model,x,True)
        self.assertEqual(advance.shape,(18,10,2))
        upper,strong=C.subsets(model,x,y)
        self.assertTrue((C.score(y,act).mean(1)<=upper).all())
        self.assertTrue((C.score(y,early)<=strong).all())
        for key,retained in C.rules(x,x,y):
            self.assertEqual(retained.shape,(18,2),key)
            self.assertTrue((retained[:,:,None]==x[:,None,:]).any(2).all())
            self.assertTrue((retained[:,0]!=retained[:,1]).all())

    def test_quantized_state(self):
        rng=np.random.default_rng(122)
        x=rng.integers(0,256,(54,8),dtype=np.uint8)
        y=rng.random((54,16,10))>.5
        a,state,lookup=C.compact(x,x,y)
        self.assertEqual(a.shape,(54,10))
        self.assertEqual(state.nbytes,108)
        acc=np.zeros((54,2),np.int64)
        for v in x.T:
            acc=np.clip(acc+lookup[v],-127,127)
        np.testing.assert_array_equal(acc,state)
