import unittest

import numpy as np

from scripts.aggregate_results import physical_fetch_likelihood_checks as A

Q = A.Q


class LikelihoodTest(unittest.TestCase):
    def test_tied_and_unseen_gripper_signatures(self):
        x = np.array([0,0,2,2,2])[:,None,None]
        s = np.full((len(x),1),43)
        labels = np.log(A.MID[[0,0,1,1,1]])
        query = np.arange(4)[:,None,None]
        t = np.full((4,1),43)
        answer = Q.loglike(x,s,labels,query,t,1.)
        np.testing.assert_allclose(answer,A.lookup(x,s,labels,query,t,1.)[0])
        expected = [[.75,.2],[.5,.5],[.25,.8],[.25,.8]]
        np.testing.assert_allclose(np.exp(answer[:,0,:2]),expected)
        np.testing.assert_allclose(np.exp(answer[:,0,2:]),.5)

    def test_crossed_profiles_and_interleaved_observation_order(self):
        rng = np.random.default_rng(630)
        draws = dict(commands=np.tile(np.arange(40)+36,(3,2,1)),
                     order=np.stack([rng.permutation(80) for _ in range(3)]))
        tags,row,k = A.order(draws)
        content = rng.normal(size=(18,40,8))
        np.testing.assert_array_equal(Q.ordered(content,draws),content[row,k])
        self.assertEqual(tags.shape,(27,80))
        np.testing.assert_array_equal(tags//128,(draws["order"]//40).repeat(9,axis=0))
        for j in range(27):
            selected = (row[j]%3)
            np.testing.assert_array_equal(selected,np.where(tags[j]>=128,j%3,j%9//3))

    def test_state_size_streaming_and_missing_object(self):
        rng = np.random.default_rng(519)
        ll = np.log(rng.random((4,80,8))*.9+.1)
        mu = rng.normal(size=(4,80,2))
        tags = np.tile(np.r_[np.arange(40)+36,np.arange(40)+164],(4,1)).astype(np.uint8)
        state = np.zeros(4,A.STATE)
        prior = np.array([-2.,.61])
        self.assertEqual(state.itemsize,146)
        for n in range(80):
            A.update(state,tags[:,n],ll[:,n],mu[:,n,0])
            if n+1 in A.PREFIXES:
                decoded = A.decode(state,prior,1.)
                expected = Q.states(ll,tags,mu,n+1)
                for k,part in zip(("evidence","friction","count"),expected):
                    np.testing.assert_array_equal(state[k],part)
                if n+1<=40:
                    np.testing.assert_array_equal(decoded[:,2:],np.tile(prior,(4,1)))
        np.testing.assert_array_equal(state["count"],np.full((4,2),40))

    def test_untouched_suffix(self):
        rng = np.random.default_rng(521)
        tag = np.arange(80)[None,:].astype(np.uint8)
        x = rng.normal(size=(1,80,8))
        mu = rng.normal(size=(1,80,2))
        before = Q.states(x,tag,mu,20)
        x[:,20:] = 1.e8
        mu[:,20:] = -1.e8
        tag[:,20:] = 230
        for expected,observed in zip(before,Q.states(x,tag,mu,20)):
            np.testing.assert_array_equal(observed,expected)


if __name__=="__main__":
    unittest.main()
