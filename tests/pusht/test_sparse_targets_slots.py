import unittest
import numpy as np
from scripts.aggregate_results import sparse_targets_slots as S


class SlotTests(unittest.TestCase):
    def test_ratios_cluster_siblings_and_seeds(self):
        x = np.arange(288).reshape(3,96)
        mask = x%7==2
        out = S.ratio(x,mask)
        self.assertEqual(out["mean"],x[mask].mean())
        self.assertEqual(out["count"],mask.sum())
        self.assertIsNone(S.ratio(x,x<0))

    def test_order_and_no_hit(self):
        tags = np.tile([5,6,7],(4,1))
        idx = np.array([[3,6],[5,12],[5,7],[2,3]])
        n,tag,other = S.marked(idx,tags)
        np.testing.assert_array_equal(n,[1,1,2,0])
        np.testing.assert_array_equal(tag[n==1],[6,5])
        np.testing.assert_array_equal(other[n==1],[3,12])

    def test_cross_terms(self):
        self.assertEqual(S.parts(8.,4.,6.,2.),(2.,4.))
        self.assertEqual(S.parts(0.,0.,0.,4.),(-2.,-2.))
