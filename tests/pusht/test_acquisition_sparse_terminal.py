import unittest

import torch

from scripts.train_scorer import acquisition_sparse_terminal_cpu as T
from scripts.train_scorer.acquisition_pusht_test import artificial


class TerminalFeedback(unittest.TestCase):
    def test_final_gradient_matches_terminal_only_with_ragged_clocks(self):
        torch.manual_seed(171)
        source, b = artificial()
        A, F, Z = T.R.A, T.R.F, T.R.Z
        d = {k:source[k] for k in Z.INPUTS}
        d['q'][0] = F.FIRST
        target = torch.randn(len(d['q']), 9, 2, b['mean'].numel())
        y = dict(y=target @ b['basis'], squared=target.square().sum(-1))
        base,adapter = A.Reader(), A.Reader(True)
        torch.nn.init.normal_(adapter.head[-1].weight,std=.2)
        model=F.R.Scorer(hidden=16)
        direct=Z.SparseBatch(d,y,b,base,adapter,mixed=False)
        control=T.OnlyFinal(d,y,b,base,adapter)
        rows=torch.arange(len(d['q'])).flip(0)
        tape=torch.rand(direct.steps,len(rows),4)
        def run(stream):
            loss,returns,lp=stream.estimate(model,rows,tape)
            grads=torch.autograd.grad(loss.sum(),model.parameters())
            return returns,lp,torch.cat([g.flatten() for g in grads])
        reference,check=run(direct),run(control)
        for x,y in zip(reference,check):
            torch.testing.assert_close(x,y,rtol=1e-4,atol=2e-6)
        self.assertGreater(float(check[-1].norm()),0.)
        self.assertEqual(control.counts['sampled_queries'],control.counts['active_decisions'])
        self.assertGreater(control.counts['sampled_queries'],direct.counts['sampled_queries'])


if __name__=='__main__':
    unittest.main()
