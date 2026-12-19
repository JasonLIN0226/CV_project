from itertools import combinations
import unittest

import numpy as np
import torch

from scripts.train_scorer import lewm_rate as fit
from scripts.evaluate import lewm_rate as score

le = fit.le


def fake(n):
    torch.manual_seed(23)
    q = torch.arange(n)%7+50
    x = torch.randn(n,57,192)
    native = torch.zeros(n,12,192)
    for i,u in enumerate(q):
        native[i,:u//5+1] = x[i,u%5:u+1:5]
    batch = dict(x=native,q=q//5,act=torch.randn(n,2,3,10),
                 pred=torch.randn(n,2,192),target=torch.randn(n,2,192))
    return batch,x,q,fit.schedule(q)


class TestRate(unittest.TestCase):
    def test_schedule(self):
        for clock in range(45,57):
            ring, stream, native = [], [], []
            for t in range(clock+1):
                if t%5==clock%5:
                    if len(ring)==3:
                        stream.append(ring[0])
                        native.append(ring.pop(0))
                    ring.append(t)
                else:
                    stream.append(t)
            self.assertEqual(stream,fit.write_order(clock,True))
            self.assertEqual(native,fit.write_order(clock,False))
            self.assertEqual(ring,[clock-10,clock-5,clock])
            self.assertFalse(set(stream).intersection(ring))
            self.assertEqual(stream,fit.write_order(clock+5,True)[:len(stream)])

    def test_native(self):
        base,x,q,_ = fake(96)
        rows = torch.arange(96)
        for slot in range(2):
            t = q+(slot-1)*5
            old,ctx,p,y = le.read(base,rows,slot)
            z = le.dp.gather(x,rows,t[:,None]-torch.tensor([10,5,0]))
            self.assertTrue(torch.equal(z.flatten(1),ctx[:,:576]))
            ids = torch.stack((t%5,t-15),1)
            self.assertTrue(torch.equal(fit.memory(x,rows,t,ids)[0],le.memory(base['x'],rows,old,ids//5)[0]))

    def test_online(self):
        _,x,q,tables = fake(96)
        u = q-5
        for order in tables.values():
            slots = order[u]
            result = score.diverse(x,slots)
            other = x.clone()
            for i,t in enumerate(u):
                other[i,t-10:t+1:5] = -1e3
                other[i,t+1:] = 1e3
            self.assertTrue(torch.equal(result,score.diverse(other,slots)))
            for i in range(len(x)):
                slots_i = slots[i,slots[i]>=0].tolist()
                kept = slots_i[:2]
                for j in slots_i[2:]:
                    kept = list(max(combinations(kept+[j],2),key=lambda p:
                        float((x[i,p[0]]-x[i,p[1]]).square().sum())))
                self.assertEqual(kept,result[i].tolist())

    def test_swaps(self):
        _,x,q,tab = fake(24)
        q = torch.full((24,),50)
        q[:3] = 56
        for order in tab.values():
            ids = order[q]
            donor,foreign,ok = score.swaps(q,ids)
            self.assertFalse(ok[:3].any())
            self.assertTrue(ok[3:].all())
            self.assertTrue((donor[ok]//3!=torch.arange(24)[ok]//3).all())
            self.assertTrue((foreign[~ok]==-1).all())
            mask = (ids>=0)&ok[:,None]
            self.assertTrue(torch.equal((q[donor,None]-foreign)[mask],(q[:,None]-ids)[mask]))

    def test_modes(self):
        _,x,q,tables = fake(6)
        rows = torch.arange(6)
        modes = torch.tensor([0.,.25,.4,.8,.8,.8])[:,None]
        for table in tables.values():
            order = table[q]
            clear = torch.ones(6,1)
            clear[-1]=0
            noise = torch.ones(order.shape)
            noise[-2,1]=0
            ids = fit.sample(order,torch.rand(order.shape),modes,clear,noise)
            self.assertEqual(ids[0,:2].tolist(),order[0,order[0]>=0][-2:].tolist())
            self.assertEqual(ids[1,:2].tolist(),order[1,order[1]>=0][[0,-1]].tolist())
            self.assertEqual((ids[2]>=0).sum(),2)
            self.assertTrue(torch.equal(ids[3],order[3]))
            self.assertEqual(int(ids[-2,1]),-1)
            z,mask = fit.memory(x,rows,q,ids)
            self.assertFalse(z[~mask].any())
            self.assertFalse(mask[-1].any())

    def test_uniform(self):
        base,x,q,tables = fake(7)
        model = le.Adapter()
        torch.nn.init.normal_(model.out[-1].weight)
        _,ctx,pred,target = le.read(base,torch.arange(len(q)),1)
        order = tables['native'][q]
        out,n = score.random_loss(x,order,q,model.eval().requires_grad_(False),ctx,pred,target)
        direct = []
        for i in range(len(x)):
            pairs = torch.tensor(list(combinations(order[i,order[i]>=0].tolist(),2)))
            rows = torch.full((len(pairs),),i)
            z = model(ctx[rows],fit.memory(x,rows,q[rows],pairs))
            direct.append(float((pred[i]+z-target[i]).square().mean()))
        np.testing.assert_allclose(out,direct,rtol=1e-5)

    def test_cpu(self):
        b = fake(13)
        nets,meta = fit.fit(b,17,epochs=2)
        self.assertEqual(meta['updates_each'],2)
        self.assertEqual(meta['parameters'],271008)
        self.assertEqual(len(set(meta['final'].values())),3)


if __name__=='__main__':
    unittest.main()
