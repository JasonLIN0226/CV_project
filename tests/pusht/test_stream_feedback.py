"""Small exhaustive checks of action ordering, credit assignment and deployment features."""
import itertools
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from bounded_memory.environments.pusht import retention_pusht_cog as R
from scripts.train_scorer import pusht_feedback as F
from scripts.train_scorer import room_feedback as H


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(41)
        self.d={'q':torch.tensor([8,7]),'p':torch.tensor(self.rng.normal(size=(2,9,128)),dtype=torch.float32),
                'actions':torch.tensor(self.rng.normal(size=(2,21,2)),dtype=torch.float32)}
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory=Path(self.tmp.name)
        (self.directory/'costs').mkdir()
        self.cost={}
        for t in range(6,9):
            n=math.comb(t-3,2)
            table=self.rng.random((2,n,2)).astype(np.float32)
            torch.save(torch.from_numpy(table),self.directory/'costs'/f'{t}.pt')
            self.cost[t]=table.mean(-1)

    def test_fixed_survivors(self):
        for dense in (False,True):
            values=F.held_costs(self.directory,self.d['q'],dense)
            for row,q in enumerate(self.d['q'].tolist()):
                for t in range(6,q+1):
                    for i,j in itertools.combinations(range(t-3),2):
                        col=F.pair_id(i,j)
                        expected=self.cost[q][row,col]
                        if dense:
                            expected=.5*expected + .5*sum(self.cost[u][row,col] for u in range(t,q))/(q-6)
                        self.assertAlmostEqual(values[t][row,col].item(),expected,places=6)

    def test_disabled_history_has_no_action_dependent_early_cost(self):
        q=self.d['q']
        enabled=torch.zeros(9,2,dtype=torch.bool)
        recent=torch.tensor(self.rng.random((2,9,2)),dtype=torch.float32)
        gated=F.held_costs(self.directory,q,True,(enabled,recent))
        terminal=F.held_costs(self.directory,q,False)
        for r,last in enumerate(q.tolist()):
            for t in range(6,last+1):
                delta=gated[t][r]-.5*terminal[t][r]
                np.testing.assert_allclose(delta.numpy(),delta[0].item(),atol=1e-6)

    def test_stochastic_suffix_by_explicit_enumeration(self):
        scorer=R.Scorer().eval()
        s=torch.tensor([[r,6,0,1,2] for r in range(2)])
        labels=F.stochastic_labels(self.directory,self.d,torch.arange(2),scorer,s)
        for row,q in enumerate(self.d['q'].tolist()):
            def costs(t,pool):
                result=[]
                for drop in range(3):
                    kept=[k for j,k in enumerate(pool) if j!=drop]
                    c=self.cost[t][row,F.pair_id(*kept)]
                    if t==q: result.append(np.array([c,.5*c]))
                    else:
                        nxt=kept+[t+1-4]
                        x=R.state_features(self.d['p'][row].numpy(),self.d['actions'][row].numpy(),t+1,nxt)
                        with torch.no_grad(): prob=scorer(torch.tensor(x)[None]).softmax(-1)[0].numpy()
                        v=prob@costs(t+1,nxt)
                        result.append(v+np.array([0.,.5*c/(q-6)]))
                return np.stack(result)
            values=costs(6,[0,1,2])
            for arm in (0,1):
                np.testing.assert_allclose(labels[row,:,arm].numpy(),R.soft_target(values[:,arm][None])[0],atol=2e-5)

    def test_selector_inputs(self):
        idx=torch.tensor([[0,1,3],[0,2,3]]); rows=torch.arange(2); times=torch.tensor([7,7])
        actual=F.features(self.d,rows,times,idx).numpy()
        for k in range(2):
            baseline=R.state_features(self.d['p'][k].numpy(),self.d['actions'][k].numpy(),7,idx[k].tolist())
            np.testing.assert_allclose(actual[k],baseline,atol=1e-6)
        self.assertEqual([F.pair_id(i,j) for i,j in zip(*[k.tolist() for k in F.pairs(5,'cpu')])],list(range(10)))

    def test_missing_robot_cue_neutral(self):
        db={'view':np.array([[0,2,4,-1,-1,-1,-1,-1,-1]]),'request':np.zeros((1,9,2),int)}
        p=np.array([[.9,.2,.8,.5,.5,.5,.5,.5,.5]])
        np.testing.assert_allclose(H.forecasts(db,p,8,np.array([[-1,-1]])),.5)
        np.testing.assert_allclose(H.forecasts(db,p,8,np.array([[-1,0]])),.9)

    def test_household_paired_routes_and_stochastic_budget(self):
        rng=np.random.default_rng(23)
        world={'rgb':rng.integers(256,size=(8,6,4,4,3),dtype=np.uint8),
               'transit':rng.integers(256,size=(2,5,4,4,3),dtype=np.uint8),
               'probes':np.array([[(mask>>k)&1 for k in range(3)] for mask in range(8)]),
               'read':rng.random((8,6)).astype(np.float32),'after':np.tile([0,1],(2,3,1))}
        db=H.make_examples({21:world},'val')
        value=H.sensors({21:world},db)
        stream,counts=H.streaming_site_forecasts(db,value)
        for t in range(H.FIRST,H.T):
            np.testing.assert_allclose(stream[t],H.forecasts(db,value,t,np.arange(t-H.R+1)),atol=2e-7)
        np.testing.assert_equal(counts.sum(1),10)
        features=H.frame_features(db,value)
        rows=np.where((db['route']==0)&(db['goal']==0))[0]
        np.testing.assert_equal(db['color'][rows,-4:],np.broadcast_to(db['color'][rows[0],-4:],(8,4,6)))
        np.testing.assert_equal(db['state'][rows,0].sum(),4)
        costs=H.tables(db,value)
        scorer=R.Scorer(hidden=8)
        scorer.phi[0]=torch.nn.Linear(4*features.shape[-1]+1,8)
        with torch.no_grad():
            for w in scorer.parameters(): w.zero_()
        x,labels=H.continuation_labels(features,costs,scorer,17)
        # Explicit uniform random continuation on the last two decisions.
        path=H.roll(features,np.random.default_rng(17),'stochastic',scorer)[0]
        t=H.T-2
        pool=path[-2][0].tolist()
        actual=[]
        for drop in range(3):
            i,j=[v for k,v in enumerate(pool) if k!=drop]
            a=t+1-H.R
            terminal=np.mean([costs[-1][0,H.pair_idx(*p)] for p in ((i,j),(i,a),(j,a))])
            actual.append([terminal,.5*terminal+.5*costs[-2][0,H.pair_idx(i,j)]/(len(costs)-1)])
        for arm in (0,1):
            np.testing.assert_allclose(labels[1][arm][0],R.soft_target(np.asarray(actual)[None,:,arm])[0],atol=1e-5)


if __name__=='__main__':
    unittest.main()
