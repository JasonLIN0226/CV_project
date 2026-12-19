import unittest

import numpy as np

from scripts.evaluate import slide_next as E
from scripts.evaluate import slide_next_score as S


class SplitSurfaceChecks(unittest.TestCase):
    def setUp(self):
        self.train = dict(ids=np.stack([np.roll(np.arange(16),h) for h in range(4)]),
                          probes=np.random.default_rng(17).normal(size=(4,9,16,3)),
                          geometry=np.zeros((4,2)),
                          y=np.random.default_rng(42).uniform(size=(4,9,16,8))<.45)
        self.profile,self.x = S.readings(self.train,self.train)
        self.model = S.Decoder(self.profile,self.train,(None,True,1,.5))

    def test_tracks(self):
        fields = E.surfaces(74101).reshape(3,3,2,2)
        self.assertTrue((fields[:,:,0] == fields[:, :1,0]).all())
        self.assertTrue((fields[:,:,1] == fields[:1, :,1]).all())

    def test_menu(self):
        acts = np.concatenate((E.commands(E.PROBES),E.commands(E.DELIVERY)))
        np.testing.assert_allclose(acts[:,:,0].sum(1),4.45)
        self.assertEqual(len(np.unique(acts,axis=0)),32)

    def test_tokens(self):
        command = self.train['ids'][:,:8].repeat(9,0)
        np.testing.assert_array_equal(command,self.x//16)
        np.testing.assert_array_equal(self.x%16,np.take_along_axis(self.profile,command,1))

    def test_opposite_ignored(self):
        left = self.x[:2,:3]
        add = np.column_stack([left,np.full(2,160,np.uint8)])
        np.testing.assert_allclose(self.model.predict(left)[:,:8],self.model.predict(add)[:,:8])

    def test_true_writes(self):
        for method in (lambda x:S.project(self.model,x),S.reservoir,lambda x:S.nominate(x,np.arange(256),True)):
            pair = method(self.x)
            self.assertEqual(pair.nbytes,len(pair)*2)
            self.assertTrue((pair[:,0]!=pair[:,1]).all())
            self.assertTrue((pair[:,:,None]==self.x[:,None,:]).any(2).all())

    def test_single_sign(self):
        sample = np.array([[1,17,33,49,65,81,97,113],[1,17,33,49,65,81,97,161]],np.uint8)
        key = -(np.arange(256,dtype=float)//16%8)
        np.testing.assert_array_equal(S.nominate(sample,key,True),np.array([[1,17],[1,161]]))

    def test_belief_state(self):
        belief = S.Belief(self.model,self.profile)
        state = belief.encode(self.x)
        self.assertEqual(state.nbytes, len(state)*2)
        self.assertTrue(np.all(state[:9,1]==0))
        self.assertTrue(np.allclose(belief.predict(state,None).shape,(36,16,8)))

    def test_donor_sides(self):
        y = np.zeros((32,3,3,16,8),bool)
        action = np.zeros((32,3,3,8),int)
        for j in range(3):
            y[:,j,:,j,::2] = True
            y[:,:,j,j,1::2] = True
            action[:,j,:,::2] = j
            action[:,:,j,1::2] = j
        scores = S.field_swaps(y.reshape(-1,16,8),action.reshape(-1,8))
        np.testing.assert_allclose(scores['requested'],2/3)
        np.testing.assert_allclose(scores['opposite'],0)


if __name__=='__main__':
    unittest.main()
