"""Cross-check policy occupancy, conditional interventions, and continuation pricing."""
import unittest

import torch

import test_pusht_exact_dp as previous
from scripts.evaluate.optimization_pusht_nodes import panel
from scripts.evaluate.optimization_pusht_survival import intervene
from scripts.evaluate.pusht_survival import survival
from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_objectives import records


class Credit(unittest.TestCase):
    def test_node_weighted_gradients_equal_exhaustive_parameter_gradient(self):
        c=self.c
        for mixed in (False,True):
            for tau in (1.,.3):
                ref=previous.PushTExactDPTest()
                ref.setUp()
                ref.model.load_state_dict(c.model.state_dict())
                with torch.no_grad():
                    for param in ref.model.head[2].parameters():
                        param.div_(tau)
                expected=torch.stack([ref.enumerate_risk(r,mixed) for r in self.rows]).mean()
                grads=torch.autograd.grad(expected,tuple(ref.model.parameters()))
                panel(c.model,c.d,c.costs,self.rows,self.marker,mixed,tau,parameter_gradient=True)
                for k,(p,g) in enumerate(zip(c.model.parameters(),grads)):
                    torch.testing.assert_close(p.grad,g/tau if k>=len(grads)-2 else g,rtol=1e-4,atol=2e-6)

    def setUp(self):
        self.c=previous.PushTExactDPTest()
        self.c.setUp()
        self.rows=torch.tensor([1,3])
        self.last=torch.tensor([2,3])
        self.marker=torch.zeros(2,10,dtype=torch.bool)
        self.marker[torch.arange(2),self.last]=True

    def test_backward_intervention_matches_old_code_and_node_identity(self):
        c=self.c
        costs={t:m[self.rows] for t,m in c.costs.items()}
        ref,contrast=survival(c.model,c.d,c.costs,self.rows,self.marker)
        v,_=intervene(c.model,c.d,costs,self.rows,self.last,2,1.)
        state,_=panel(c.model,c.d,c.costs,self.rows,self.marker,True,1.)
        torch.testing.assert_close(torch.tensor(state['initial']),torch.tensor(ref))
        for idx,offset in ((0,0),(-1,3)):
            expected=torch.tensor(contrast)[:,:,offset:offset+3]
            torch.testing.assert_close(v[:,0,0,idx,-1],expected[:,:2].mean(1))
            torch.testing.assert_close(v[:,0,1,idx,-1],expected[:,2])
        natural=torch.tensor(state['natural'])
        torch.testing.assert_close(natural[:,6],v[:,1,1,0,-1,0]-v[:,1,0,0,-1,0])
        torch.testing.assert_close(natural[:,7],v[:,1,0,0,-1,1]-v[:,1,1,0,-1,1])
        torch.testing.assert_close(natural[:,5],.5*(natural[:,6]-natural[:,7]))

    def test_protected_survival_chain_for_both_capacities(self):
        c=self.c
        for p in c.model.parameters():
            p.data.zero_()
        for budget in (1,2):
            costs=({t:m[self.rows] for t,m in c.costs.items()} if budget==2 else
                   {t:torch.rand(2,t-3) for t in range(5,10)})
            v,delay=intervene(c.model,c.d,costs,self.rows,self.last,budget,1.)
            for j,lam in enumerate((0,.25,.5,.75,1)):
                prob=1-(1-lam)/(budget+1)
                expected=prob**delay.float()
                for pool in (0,1):
                    torch.testing.assert_close(v[:,pool,0,j,:,2],expected)
                    torch.testing.assert_close(v[:,pool,1,j,:,2],torch.zeros_like(expected))

    def test_all_continuations(self):
        c=self.c
        for dense in (True,False):
            gen=torch.Generator().manual_seed(832)
            states,Q,current=records(c.model,c.d,self.rows,c.costs,dense,gen)
            torch.testing.assert_close(current,B.DP.risk(c.model,c.d,c.costs,self.rows,dense))
            for (r,t,i,j,a),value in zip(states.tolist(),Q):
                q=int(c.d['q'][r])
                def exact(clock,pool):
                    after=[]
                    for action in range(3):
                        left,right=pool[:action]+pool[action+1:]
                        price=c.costs[clock][r,B.F.pair_id(left,right)]
                        w=(.5 if dense else 1.) if clock==q else (.5/(q-6) if dense else 0.)
                        if clock==q:
                            after.append(torch.ones(4)*(w*price))
                        else:
                            child=exact(clock+1,[left,right,clock-3])
                            x=B.F.features(c.d,torch.tensor([r]),torch.tensor([clock+1]),
                                           torch.tensor([[left,right,clock-3]]))
                            prob=c.model(x)[0].softmax(-1)
                            law=torch.tensor([1.,1.,clock-4])/(clock-2)
                            after.append(w*price+torch.stack((child[2,0],law@child[:,1],
                                                              prob@child[:,2],child[:,3].min())))
                    return torch.stack(after)
                torch.testing.assert_close(value,exact(t,[i,j,a]),rtol=1e-5,atol=1e-6)


if __name__=='__main__':
    unittest.main()
