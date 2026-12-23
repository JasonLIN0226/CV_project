"""Numerical checks for the score correction, value targets, and streaming budget."""
import torch
from scripts.train_scorer import sampled_value as s
from scripts.train_scorer import unified_fetch as fetch


def check():
    torch.manual_seed(314159)
    x = torch.randn(3,dtype=torch.float64,requires_grad=True)
    p = x.softmax(-1)
    values = torch.tensor([.27,2.,-.5],dtype=x.dtype)
    c = torch.tensor([-.7,.38,-2.],dtype=x.dtype)
    truth = torch.autograd.grad((values*p).sum(),x,retain_graph=True)[0]
    est = 0.
    for i in range(3):
        for j in range(3):
            a = torch.tensor([[[i,j]]])
            est = est + (p[i]*p[j]).detach()*s.corrected(x.log_softmax(-1).expand(1,1,2,-1),
                                                           c.expand(1,1,2,-1),a,values[a])
    torch.testing.assert_close(truth,torch.autograd.grad(est,x)[0],rtol=1.e-10,atol=1.e-10)
    q = torch.tensor([[2.,4.],[3.,5.],[6.,7.]],requires_grad=True)
    lp = torch.tensor([[.5,.5]]*3).log()
    z = torch.tensor([.2,.3,.5])
    torch.testing.assert_close(s.target(z,q,lp),torch.tensor([4.2,6.8,.5]))
    torch.testing.assert_close(s.target(z,q,None),torch.tensor([3.2,6.3,.5]))
    assert not s.target(z,q,lp).requires_grad
    assert (s.improve(q,lp,.1)[:,0]>.99).all()
    for b in (1,2,8):
        net = s.Survivor(9)
        obs = torch.randn(5,b+1,9)
        clock = torch.arange(5)
        pool = torch.arange(b+1)[None].expand(len(obs),-1)
        old = net(obs,clock,pool)
        obs[:,0] += .5
        torch.testing.assert_close(old[:,0],net(obs,clock,pool)[:,0])
        torch.testing.assert_close(old.flip(1)[:,-1:],net(obs.flip(1),clock,pool)[:,-1:])
        assert old.shape==pool.shape
    data = fetch.load("pickup",17,torch.device("cpu"))
    for mode in ("ac","fqi","corrected"):
        policy,logits,meta,critic = s.train(data,data.train_ids[:16],17,mode,epochs=2,k=4)
        assert meta["visits"]==128 and 0<meta["forecasts"]<=128 and meta["decisions"]==1792
        ids = data.train_ids[16:24]
        kept = s.base.sampler.greedy_memory(logits,ids,budget=2,steps=14)
        assert kept.shape==(8,2) and (kept[:,0]<kept[:,1]).all()
    print("PASS: score expectation, Bellman targets, detached update, budgets and all three smoke fits")


if __name__=="__main__":
    check()
