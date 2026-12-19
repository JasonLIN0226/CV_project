import unittest
import numpy as np
from scripts.aggregate_results import fetch_pairing as P

class Matched(unittest.TestCase):
    def test_order_and_hidden_action(self):
        c=np.tile(np.arange(8),(3,2,1))
        y=np.broadcast_to((8*np.arange(8)[:,None]+np.arange(8))[None,:,:,None],(3,8,8,1))
        x,ys=P.episodes(c,y,12,33)
        self.assertTrue(np.array_equal(np.sort(x//32,axis=1),np.tile(np.arange(8),(len(x),1))))
        z=np.take_along_axis(x,np.argsort(x//32,axis=1),axis=1)%32
        np.testing.assert_array_equal(ys[:,:,0],(z[:,:4,None]*8+z[:,None,4:]).reshape(len(x),16))

    def test_missing_sensor_and_position(self):
        t=np.arange(33*33).reshape(33,33,1)
        x=np.array([[6*32+2,1*32+13]])
        y=P.forecast(x,t).reshape(4,4)
        self.assertEqual(y[1,2],t[13,2,0])
        self.assertEqual(y[0,0],t[-1,-1,0])
        self.assertEqual(y[3,2],t[-1,2,0])

    def test_causal_dp_one_step(self):
        rng=np.random.default_rng(33)
        t=rng.random((33,33,2))
        prob=rng.random(64)
        prob/=prob.sum()
        v=P.value(t,prob)
        for i,j in [(1,7),(40,11),(42,52)]:
            self.assertAlmostEqual(v[1][i,j],sum(prob[k]*max(v[0][i,j],v[0][i,k],v[0][j,k]) for k in range(64)))

    def test_irreversible(self):
        rng=np.random.default_rng(11)
        x=32*np.tile(np.arange(8),(8,1))+rng.integers(32,size=(8,8))
        v=P.value(rng.normal(size=(33,33,1)),np.ones(64)/64)
        out=P.keep(x,v)
        for i in range(2,7):
            y=P.keep(x[:,:i+1],v[7-i:])
            for p,q,r in zip(y,out,x[:,i+1:]):
                self.assertTrue(set(q)<=set(np.r_[p,r]))
    def test_failures(self):
        valid=np.ones((1,8,8,3),bool)
        valid[:,0]=False
        bad=np.zeros((1,8,8),bool)
        bad[:,:,0]=True
        y=P.score_bank(dict(contact=valid,violation=bad,delta=np.zeros((1,8,8,3))),[.1,.12],.11)
        self.assertEqual(y[...,0].sum(),49)
        self.assertEqual(y[...,1].sum(),0)

if __name__=='__main__':
    unittest.main()
