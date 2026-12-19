"""Causal execution and sensor tests for the development collision experiments."""
import unittest
from unittest.mock import patch
import numpy as np
from scripts.aggregate_results import physical_fetch_length as H
from scripts.aggregate_results import physical_fetch_proprioception as A
from scripts.aggregate_results import physical_fetch_local_evidence as E
from scripts.aggregate_results import physical_fetch_rich as R


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(312)

    def test_full_and_streaming(self):
        x = self.rng.normal(size=(7,80,2))
        tags = self.rng.integers(0,256,(7,80),dtype=np.uint8)
        tags[0] = 0
        tags[1] = 255
        mean = np.array([-.1,.7])
        for n in H.STEPS:
            a = H.full_read(x[:,:n],tags[:,:n],mean)
            b = H.summarize(x[:,:n],tags[:,:n],mean)
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(a[0,2:],mean)
            np.testing.assert_array_equal(a[1,:2],mean)
            pair = H.summarize(x[:,:n],tags[:,:n],mean,True)
            np.testing.assert_array_equal(pair[:,-2:].sum(1).reshape(7,2).sum(1), np.full(7,n))

    def test_command_address(self):
        rng = self.rng
        d = dict(commands=rng.integers(35,96,(3,2,40)),order=rng.random((3,80)).argsort(1))
        raw = rng.normal(size=(3,2,3,40,2))
        obs, tags = H.combine(raw,d)
        for j in range(27):
            f = j//9
            for t in range(80):
                s = d['order'][f,t]
                puck, idx = divmod(s,40)
                p = j%3 if puck else (j//3)%3
                self.assertEqual(int(tags[j,t]),128*puck+d['commands'][f,puck,idx])
                self.assertTrue((obs[j,t]==raw[f,puck,p,idx]).all())

    def test_irreversibility_and_prefix(self):
        def simple(model, params, geometry):
            return np.broadcast_to(params.sum(2)[:,:,None,None], (*params.shape[:2],16,5))
        x = self.rng.normal(size=(16,11,2))
        tags = self.rng.integers(0,256,(16,11),dtype=np.uint8)
        for early in (False,True):
            with patch.object(H.P,'forecast',simple), patch.object(H,'STEPS',tuple(range(3,12))):
                t, _ = H.writes(x,tags,None,np.ones(2),np.zeros(3),early)
                y = x.copy()
                y[:,7:] = 50
                check,_ = H.writes(y,tags,None,np.ones(2),np.zeros(3),early)
            prev = np.tile([0,1],(len(x)*(5 if early else 1),1))
            for step, mem in t.items():
                live = np.column_stack([prev,np.full(len(prev),step-1)])
                self.assertTrue((mem[:,:,None]==live[:,None]).any(2).all())
                self.assertTrue((mem[:,0]<mem[:,1]).all())
                if step<=7:
                    np.testing.assert_array_equal(mem,check[step])
                prev = mem

    def test_rich_storage(self):
        x = self.rng.normal(0,.15,(12,26,2))
        for unit, byte in [(0.,417),(.0001,105),(.001,105)]:
            z = R.pack(x,unit)
            self.assertEqual(z[0].nbytes+1,byte)
            np.testing.assert_allclose(R.unpack(z,unit),x,atol=unit/2,rtol=0.)

    def test_active_puck_and_gripper_only(self):
        def bank(n):
            return dict(cal_traces=self.rng.uniform(-.2,.2,(n,2,3,8,26,18)),
                        cal_history=np.zeros((n,2,4,9)),order=np.tile(np.arange(16),(n,1)),
                        success=np.zeros((n,9,16,5),bool))
        a,b = bank(8),bank(3)
        bins,x,_ = A.encode(a,b,.0001)
        b['cal_traces'][:,0,:,:,:,6:9] = 100.
        b['cal_traces'][:,1,:,:,:,3:6] = 100.
        b['success'][:] = True
        z,v,_ = A.encode(a,b,.0001)
        np.testing.assert_array_equal(bins,z)
        np.testing.assert_array_equal(x,v)
        b['cal_traces'][:,1,...] = 0.
        np.testing.assert_array_equal(A.encode(a,b,.0001)[1],x)
        self.assertEqual(x.dtype,np.uint8)

    def test_side_evidence_is_local(self):
        rng = self.rng
        b = rng.integers(16,size=(800,16))
        y = rng.random((800,16,15))
        m = E.Local(b,y)
        x = np.array([[3,30,143],[2,30,143]],dtype=np.uint8)
        p = m.predict(x)
        np.testing.assert_array_equal(p[0,1:],p[1,1:])
        self.assertGreater(np.max(abs(p[0,0]-p[1,0])),.001)


if __name__=='__main__':
    unittest.main()
