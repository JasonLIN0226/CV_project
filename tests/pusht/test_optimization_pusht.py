"""Check actor temperatures, all-action gradients, occupancy, and greedy policies."""
import unittest
import torch

from scripts.train_scorer import optimization_pusht as B
import test_pusht_exact_dp as previous


class TestTemperature(unittest.TestCase):
    def setUp(self):
        self.case = previous.PushTExactDPTest()
        self.case.setUp()

    def test_schedule(self):
        for arm in ('B1', 'B2', 'B3', 'B4'):
            self.assertEqual(B.temperature(arm, 0), 1.)
            self.assertEqual(B.temperature(arm, 29), .1 if arm in ('B2', 'B4') else 1.)

    def test_temperature_and_exhaustive_paths(self):
        c = self.case
        for tau in (1., .3, .1):
            for mixed in (False, True):
                ref = previous.PushTExactDPTest()
                ref.setUp()
                ref.model.load_state_dict(c.model.state_dict())
                with torch.no_grad():
                    for param in ref.model.head[2].parameters():
                        param.div_(tau)
                actual = B.risk(c.model, c.d, c.costs, c.rows, mixed, tau)
                expected = torch.stack([ref.enumerate_risk(r,mixed) for r in c.rows])
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
                a = torch.autograd.grad(actual.sum(), tuple(c.model.parameters()))
                b = torch.autograd.grad(expected.sum(), tuple(ref.model.parameters()))
                for idx, (got, want) in enumerate(zip(a, b)):
                    torch.testing.assert_close(got, want/tau if idx>=len(b)-2 else want,
                                               atol=1e-5, rtol=1e-4)

    def test_forward_occupancies(self):
        c = self.case
        marker = torch.zeros((len(c.rows), 10), dtype=torch.bool)
        marker[:, 2] = True
        for tied in (False, True):
            if tied:
                for p in c.model.parameters():
                    p.data.zero_()
            values = B.evaluate(c.model, c.d, c.costs, c.rows, marker, .57)
            for i, temp in enumerate((.57, 1., .3, .1)):
                for mixed in (False, True):
                    expected = B.risk(c.model, c.d, c.costs, c.rows, mixed, temp)
                    actual = values[:, i, 0]
                    if mixed:
                        actual = torch.where(c.d['q'][c.rows] > B.F.FIRST,
                                             values[:, i, :2].mean(-1), actual)
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
            _, path = B.F.trace(c.d, c.rows, c.model)
            for ix, row in enumerate(c.rows):
                q = int(c.d['q'][row])
                i,j = path[ix,q-B.F.FIRST]
                self.assertAlmostEqual(float(values[ix,-1,0]), float(c.costs[q][row,B.F.pair_id(i,j)]), places=5)
                self.assertEqual(bool(values[ix,-1,2]),bool(i==2 or j==2))
                if tied:
                    self.assertAlmostEqual(float(values[ix,0,2]),(2/3)**(q-5), places=5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA worker required')
    def test_dynamic_temperature_graph(self):
        c=self.case
        model=c.model.cuda()
        data={k:v.cuda() for k,v in c.d.items()}
        costs={k:v.cuda() for k,v in c.costs.items()}
        rows=c.rows.cuda()
        replay=B.capture(model,data,costs,rows,True)
        for tau in (1.,.5,.1):
            rows=rows.flip(0)
            expected=B.risk(model,data,costs,rows,True,tau).mean()
            grads=torch.autograd.grad(expected,tuple(model.parameters()))
            actual=replay(rows,tau)
            torch.testing.assert_close(actual,expected)
            for p,g in zip(model.parameters(),grads):
                torch.testing.assert_close(p.grad,g,rtol=1e-4,atol=1e-6)
                p.data.add_(g,alpha=-.01)


if __name__=='__main__':
    unittest.main()
