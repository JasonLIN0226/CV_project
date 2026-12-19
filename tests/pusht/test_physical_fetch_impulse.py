import unittest
from itertools import product

import numpy as np

from scripts.aggregate_results import physical_fetch_impulse as I
from scripts.aggregate_results import physical_fetch_impulse_checks as A


class ImpulseTest(unittest.TestCase):
    def test_every_signed_transition_and_independent_fields(self):
        histories = {0:()}
        for _ in range(4):
            for state, prefix in list(histories.items()):
                for digit in range(4):
                    next_state = min(8,max(-7,state+2*digit-3))
                    histories.setdefault(next_state, (*prefix,digit))
        self.assertEqual(sorted(histories),list(range(-7,9)))
        for obj, channel, old, digit in product(range(2),range(2),histories,range(4)):
            sequence = [*histories[old],digit]
            x = np.array([[128*obj+16*i+(v*4**channel)+2*4**(1-channel)
                           for i,v in enumerate(sequence)]],np.uint8)
            result = I.packed(x,True)
            np.testing.assert_array_equal(result,A.levels(x,True)[0])
            self.assertEqual(result[0,2*obj+channel],min(8,max(-7,old+2*digit-3)))

    def test_two_signed_bytes_and_saturation(self):
        t = np.arange(16,dtype=np.uint8)*16
        t[8:] += 15
        x = np.stack([t,t[::-1],t^15])
        np.testing.assert_array_equal(I.packed(x,False),[[-120,120],[-120,120],[120,-120]])
        np.testing.assert_array_equal(I.packed(x,True),[[-7,-7,8,8],[-7,-7,8,8],[8,8,-7,-7]])
        self.assertTrue(A.levels(x,True)[1].all())

    def test_pair_can_be_shared_or_goal_specific(self):
        y = np.zeros((9,16,5),bool)
        y[:,0,:2] = y[:,1,2:] = True
        choices = np.broadcast_to(np.arange(2)[None,:,None],(9,2,5))
        result = A.upper(y,choices)
        self.assertAlmostEqual(result["pair_bound"][0],.6)
        self.assertAlmostEqual(result["pair_per_goal"][0],1.)
        self.assertAlmostEqual(result["state_bound"][0],1.)

    def test_factorized_metric_and_speed_encoding(self):
        rng = np.random.default_rng(55466)
        bins = rng.integers(0,16,(31,16))
        x = rng.integers(0,256,(48,16),dtype=np.uint8)
        for twin in (True,False):
            np.testing.assert_array_equal(A.distances(bins,x,twin),I.distance(bins,x,twin))
        z = np.tile([3,4],8)[None]
        self.assertEqual(I.distance(z,np.array([[4]]),True)[0,0],10)
        self.assertEqual(I.distance(z,np.array([[4]]),False)[0,0],1)

    def test_balance_across_pucks(self):
        x = np.array([[0,16,32,48,64,80,96,112],[0,16,32,48,64,80,96,128]],np.uint8)
        rules = A.fixed(x)
        for speed in range(8):
            indices = I.J.balanced(x,speed)
            np.testing.assert_array_equal(indices,rules[f"balanced_{speed}"])
            self.assertEqual(indices[1,1],7)
            self.assertEqual(indices[0,0],speed)


if __name__=="__main__":
    unittest.main()
