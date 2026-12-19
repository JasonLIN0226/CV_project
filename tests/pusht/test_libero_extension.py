import unittest
from itertools import combinations

import numpy as np

from scripts.evaluate import libero_extension_score as study


class TestLiberoExtension(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(391)
        self.d = rng.integers(0,30,(8,9,12))
        self.table = rng.integers(0,2,(20,3,16),dtype=np.int16).astype(bool)

    def test_property_isolation(self):
        base = np.zeros((4,1,16),dtype=bool)
        base[np.arange(4),0,[0,0,1,1]] = True
        value = study.physical_bounds(base)
        for name, val in dict(physical=1,by_mass=1,by_friction=.5,common=.5,no_shared=1).items():
            np.testing.assert_array_equal(value[name],[val])
        base[np.arange(4),0,[3,3,3,3]] = True
        self.assertEqual(study.physical_bounds(base)['no_shared'][0],0)
        self.assertEqual(study.physical_bounds(base&False)['no_shared'][0],0)

    def test_tied_fifth_neighbor(self):
        d = np.array([[1,2,3,4,5,5,6]])
        y = np.zeros((7,1,16),dtype=bool)
        y[0,0,0] = True
        y[4:6,0,1] = True
        self.assertEqual(study.commands(d,y).item(),1)
        self.assertEqual(study.commands(d*0,y*False).item(),0)

    def test_retention_observable(self):
        d = self.d
        y = self.table[:12]
        first = study.retention(d,y)
        changed = d.copy()
        changed[:,5:] = 999-d[:,5:]
        np.testing.assert_array_equal(first[:,:4],study.retention(changed,y)[:,:4])
        for item in first:
            for t, (old,new) in enumerate(zip(item,item[1:]),start=2):
                self.assertTrue(set(new).issubset(set(old)|{t}))
                self.assertLess(new[0],new[1])

    def test_raw_pairs(self):
        now = self.d[:,0]
        d = self.d[:,1:]
        y = self.table[:12]
        test = self.table[12:]
        actual = study.pair_ceiling(d,now,y,test,block=5)
        for i in range(len(d)):
            choices = []
            for width in (0,1,2):
                for pair in combinations(range(d.shape[1]),width):
                    x = now[i]+d[i,list(pair)].sum(0)
                    ids = np.flatnonzero(x<=sorted(x)[4])
                    action = y[ids].mean(0).argmax(-1)
                    choices.append(test[i,np.arange(3),action])
            choices = np.asarray(choices)
            np.testing.assert_array_equal(actual['any_goal'][i],choices.max(0))
            np.testing.assert_array_equal(actual['any_shared'][i],choices[choices.sum(-1).argmax()])
            np.testing.assert_array_equal(actual['reservoir'][i],choices[-28:].mean(0))

    def test_scalar_reference(self):
        labels = self.table[:12]
        for goal in (0,1,2,None):
            paths = study.retention(self.d, labels, goal)
            for i in range(len(paths)):
                for t in range(2,9):
                    slots = [*paths[i,t-2],t]
                    def expected(items):
                        x = self.d[i,items].sum(0)
                        valid = x<=sorted(x)[4]
                        return labels[valid].sum(0)
                    pool = expected(slots)
                    scores = []
                    for k in range(3):
                        best = expected(slots[:k]+slots[k+1:]).argmax(-1)
                        values = pool[np.arange(3),best]
                        scores.append(values.sum() if goal is None else values[goal])
                    del slots[np.argmax(scores)]
                    np.testing.assert_array_equal(slots,paths[i,t-1])

    def test_compact(self):
        rng = np.random.default_rng(2354)
        x = rng.integers(-900,900,size=(24,120,10),dtype=np.int16)
        v = study.endpoints(x)
        np.testing.assert_array_equal(v,x[:,39::40,:3]-x[:,0::40,:3])
        d, _ = study.stream_pca(x,16)
        x2 = x.copy()
        x2[17:] = 0
        p, _ = study.stream_pca(x2,16)
        np.testing.assert_array_equal(p[0],d[0])
        self.assertTrue(np.all(d>=0))


if __name__ == '__main__':
    unittest.main()
