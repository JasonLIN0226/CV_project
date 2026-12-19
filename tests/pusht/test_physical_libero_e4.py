"""Independent checks of contact timing, compact retention and non-anticipative writes."""
import unittest

import numpy as np

from scripts.evaluate import physical_libero_e4 as e
from scripts.evaluate import physical_libero_e3 as old


class Interleaving(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9912)
        self.dist = rng.integers(0,128*128*3*255**2+1,(48,27,36),dtype=np.int64)
        self.target = rng.integers(0,2,(36,3,16)).astype(bool)
        self.order = e.orders(10)

    def test_siblings_share_permutations(self):
        for count in e.data.CONDITIONS:
            x = e.orders(count).reshape(16,3,e.NORD,-1)
            np.testing.assert_array_equal(x,x[:,:1].repeat(3,1))
            np.testing.assert_array_equal(x[...,1::2]+1,x[...,2::2])
            self.assertTrue(np.all(np.sort(x,axis=-1)==np.arange(7+2*count)))
            self.assertEqual(x.dtype,np.uint8)

    def test_streaming_exact_above_uint32_range(self):
        for k in (7,27):
            state = e.stream(self.dist,self.order,k)
            self.assertEqual(state.nbytes,288*e.N)
            main = self.dist[:,:k].sum(1).repeat(e.NORD,axis=0)
            np.testing.assert_array_equal(state,main)
            self.assertGreater(state.max(),2**32)

    def test_overflow_with_equal_success_keeps_latest(self):
        result = e.paths(self.dist,self.order,self.target&False)
        np.testing.assert_array_equal(result[...,0],self.order[:,:-1])
        np.testing.assert_array_equal(result[...,1],self.order[:,1:])

    def test_causal_paths_ignore_future_permutations(self):
        x = self.order.copy()
        x[:,11:] = x[:,11:].reshape(e.N,-1,2)[:,::-1].reshape(e.N,-1)
        a = e.paths(self.dist,x,self.target)
        b = e.paths(self.dist,self.order,self.target)
        np.testing.assert_array_equal(a[:,:10],b[:,:10])

    def test_crosscheck_with_previous_reference(self):
        order = e.orders(0)
        for goal in (None,0,1,2):
            result = e.paths(self.dist,order,self.target,goal=goal)
            for i in range(0,e.N,17):
                ids = order[i]
                path = old.write(self.dist[i//e.NORD,ids],self.target,goal=goal)
                np.testing.assert_array_equal(result[i],ids[np.asarray(path)])

    def test_same_action_with_fifth_neighbor_ties(self):
        x = np.zeros((1,36),np.int64)
        y = np.zeros_like(self.target)
        y[:5,:,1] = True
        y[5:,:,7] = True
        np.testing.assert_array_equal(e.action(x,y),[[7,7,7]])


if __name__=="__main__":
    unittest.main()
