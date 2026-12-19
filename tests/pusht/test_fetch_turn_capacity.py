from itertools import product
import unittest
import numpy as np
from scripts.aggregate_results import fetch_turn_capacity as F


class CapacityTests(unittest.TestCase):
    def test_feedback_changes_code(self):
        x = np.array([[1,2],[3,2]])
        y = np.eye(2,dtype=bool).reshape(2,1,2,1)
        no = np.zeros((1,2,1),int)
        yes = np.arange(2).reshape(1,2,1)
        self.assertEqual(F.evaluate(x,y,no)["messages"],2)
        self.assertEqual(F.evaluate(x,y,yes)["messages"],1)
        self.assertEqual(F.evaluate(x*0,y,no)["success"],.5)
        self.assertEqual(F.evaluate(x*0,y,yes)["success"],1.)

    def test_exhaustive(self):
        rng = np.random.default_rng(418)
        for _ in range(25):
            x = rng.integers(2,size=(5,3))
            y = rng.integers(2,size=(5,2,2,3))
            b = rng.integers(2,size=(3,5,2))
            r = F.evaluate(x,y,b)
            _,group = np.unique(x,axis=0,return_inverse=True)
            group = group.ravel()
            n = group.max()+1
            values = []
            for i,j,k in product(range(2),repeat=3):
                suffix = np.where(b[:,:,i].T==0,j,k)
                values.append(y[np.arange(5)[:,None],i,suffix,np.arange(3)[None]])
            utility = np.stack([np.stack(values)[:,group==v].sum(1) for v in range(n)],0)
            best = utility.max(1).sum()
            self.assertAlmostEqual(r["success"],best/15.)
            for size in range(1,n+1):
                if any(sum(utility[np.array(code)==j].sum(0).max(0).sum() for j in range(size))==best
                       for code in product(range(size),repeat=n)):
                    break
            self.assertEqual(r["messages"],size)

    def test_compatible_preserves_specified_values(self):
        data = np.array([[1,0,-1],[1,-1,0],[0,0,-1]])
        t,idx = F.compatible(data)
        self.assertEqual(len(t),2)
        np.testing.assert_array_equal(t[idx][data>=0],data[data>=0])
