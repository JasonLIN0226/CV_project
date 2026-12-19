import unittest
from unittest.mock import patch
import torch
from scripts.train_scorer import sparse_targets as S
from scripts.train_scorer import acquisition_sampled as sampled
from scripts.train_scorer.acquisition_pusht_test import artificial


class MatchedTargetTest(unittest.TestCase):
    def setUp(self):
        source,self.b = artificial()
        self.d = {k:source[k] for k in S.I.INPUTS}
        self.base = S.A.Reader()
        self.model = S.A.Reader(True)
        torch.nn.init.normal_(self.model.head[-1].weight,std=.2)

    def test_no_future_or_target_channel(self):
        original,meta = S.targets(self.d,self.b,self.base,self.model)
        self.assertEqual(meta["full_calls"],int((self.d["q"]-S.R.F.FIRST+1).sum()))
        self.assertLess(meta["check_max"],5e-5)
        alt = {k:v.clone() for k,v in self.d.items()}
        alt["p"][:,7:]+=100.
        alt["actions"][:,18:]+=10.
        changed = S.targets(alt,self.b,self.base,self.model)[0]
        for k in original:
            torch.testing.assert_close(original[k][:,6],changed[k][:,6])
            self.assertFalse(changed[k].requires_grad)
        self.assertFalse(torch.equal(original["y"][:,7],changed["y"][:,7]))
        with self.assertRaises(AssertionError):
            S.targets(dict(self.d,y=original["y"]),self.b,self.base,self.model)

    def test_policy_gradient_against_dense_imitation(self):
        with patch.object(S.I,"build",side_effect=AssertionError()):
            y,_ = S.targets(self.d,self.b,self.base,self.model)
        dense = {}
        q = self.d["q"]
        for t in range(S.R.F.FIRST,int(q.max())+1):
            rows = torch.where(q>=t)[0]
            data = dict(q=torch.full_like(rows,t),p=self.d["p"][rows,:t+1],
                        actions=self.d["actions"][rows,:t+12])
            costs,_,_ = S.I.build(data,self.b,self.base,self.model)
            dense[t] = torch.zeros(len(q),costs.shape[1])
            dense[t][rows] = costs.mean(-1)
        batch = S.R.Z.SparseBatch(self.d,y,self.b,self.base,self.model)
        selector = S.R.F.R.Scorer(hidden=16)
        rows = torch.arange(len(q))
        tape = torch.rand(batch.steps,len(q),16)
        loss,sample,_ = batch.estimate(selector,rows,tape)
        ref,returns,_ = sampled.surrogate(selector,self.d,dense,rows,tape)
        torch.testing.assert_close(sample,returns,atol=2e-6,rtol=1e-5)
        gradients = lambda x: torch.autograd.grad(x.mean(),tuple(selector.parameters()))
        torch.testing.assert_close(gradients(loss),gradients(ref),atol=2e-6,rtol=1e-4)
