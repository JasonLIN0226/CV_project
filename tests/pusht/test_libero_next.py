import unittest

import numpy as np

from scripts.evaluate import libero_next_score as score

src = score.src


class TestTray(unittest.TestCase):
    def test_success_depends_on_load(self):
        poses = [[.075, .18, .90], [.078, .183, .92]]
        x = src.criteria(poses, True, False, False, False)
        self.assertEqual(x['success'], [True, False, False])
        for events in ((False, False, False), (True, True, False), (True, False, True)):
            z = src.criteria(poses, *events, False)
            self.assertTrue(z['plate_only'][0])
            self.assertFalse(any(z['success']))
        poses[1][0] += .02
        self.assertFalse(any(src.criteria(poses, True, False, False, False)['success']))

    def test_proper_information_bound(self):
        y = np.zeros((score.M, 3, 16))
        for i in range(score.M):
            y[i, 0, i % 4] = 1.
            y[i, 1, i % 2] = 1.
        z = score.oracle(y)
        self.assertTrue(np.allclose(z['physical'], 2/3))
        self.assertTrue(np.allclose(z['common'], .25))
        self.assertTrue(np.allclose(z['by_package'], .5))
        self.assertTrue(np.allclose(z['by_plate'], 1/3))
        self.assertTrue(np.allclose(z['no_shared'], 2/3))
        y[:,0,-1] = 1
        self.assertTrue(np.allclose(score.oracle(y)['no_shared'], 1/3))

    def test_streaming_response(self):
        x = np.random.default_rng(2).integers(-50, 300, (10, 60, 4), dtype=np.int16)
        y = score.summarize(x)
        self.assertEqual(y.nbytes, 12*len(x))
        np.testing.assert_array_equal(y,x[:,19::20,1::2]-x[:,0::20,1::2])
        x[:,5:12] = 999
        np.testing.assert_array_equal(y,score.summarize(x))

    def test_reactive_prefix_cannot_change_profile(self):
        rng = np.random.default_rng(14)
        x = rng.integers(0,250,(score.N+score.M,4,4,4))
        y = rng.integers(0,2,(score.N+score.M,3,16))
        a = rng.integers(0,16,(score.M,3))
        est, bound = score.adaptive_duration(x,a,y[:score.N],y[score.N:])
        np.testing.assert_array_equal(est//4, a//4)
        actual = score.old.response(y[score.N:],est)
        self.assertTrue(np.all(actual <= bound))
        est2, _ = score.adaptive_duration(x,a,y[:score.N],1-y[score.N:])
        np.testing.assert_array_equal(est2,est)

    def test_no_future_in_writing(self):
        rng = np.random.default_rng(301)
        d = rng.integers(0,1300,(12,60,score.N))
        y = rng.integers(0,2,(score.N,3,16))
        a = score.old.retention(d,y)
        d[:,20:] = 0
        b = score.old.retention(d,y)
        np.testing.assert_array_equal(a[:,:19],b[:,:19])
        for t in range(1,59):
            for prev, new in zip(a[:,t-1], a[:,t]):
                self.assertTrue(set(new).issubset(set(prev) | {t+1}))

    def test_actual_transfer_gate(self):
        rng = np.random.default_rng(221)
        n, m = score.N, score.M
        y = np.zeros((n+m,3,16),dtype=bool)
        y[np.arange(n+m),:,np.arange(n+m)%4] = 1
        x = np.arange(n+m)%4
        d = (x[n:,None] != x[None,:n]).astype(int)
        hist = np.repeat(d[:,None],60,axis=1)
        now = np.zeros_like(d)
        prefix = rng.integers(0,200,(n+m,4,4,4))
        report = score.analyze(y,now,hist,prefix,d,d)
        self.assertTrue(report['eligible'])
        self.assertAlmostEqual(report['metrics']['recent']['points'],25.)
        self.assertAlmostEqual(report['metrics']['history']['points'],100.)
        self.assertAlmostEqual(report['metrics']['causal']['points'],100.)
        report = score.analyze(y,now,hist*0,prefix,d,d)
        self.assertFalse(report['eligible'])
        self.assertFalse(report['paths'])


if __name__ == '__main__':
    unittest.main()
