"""Run with the pinned public controller in a CPU allocation."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from space.memory import (counter_reservoir_action, enumerate_evictions,
                          MemoryState, execute_action)
from space.slow_basis import SlowPredictiveBasis
from space.utility import build_action_features
from scripts.evaluate import space_pusht as s


class SpaceTests(unittest.TestCase):
    def test_dependency(self):
        self.assertEqual(len(s.verify_dependency()), 40)

    def test_common_draws(self):
        state = MemoryState.empty(2, 1)
        for j in (0, 1):
            state = state.insert_first_free(torch.zeros(1), j, j)
        stream = s.stable_video_seed("row-51", 127)
        clocks = range(6, 60)
        for t, actual in zip(clocks, s.draws([51], clocks, 127)[0]):
            pool = enumerate_evictions(state, torch.zeros(1), t-4, t-4)
            expected = counter_reservoir_action(pool, current_time=t, base_seed=stream)
            self.assertEqual(actual, expected)
            state = execute_action(pool, int(actual))
            np.testing.assert_array_equal(state.timestamps.numpy(), pool.timestamps.numpy()[s.KEEP[actual]])

    def test_features(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(2, 10, 128)).astype("f")
        proxy = SimpleNamespace(obs=lambda rows, idx, t: x[rows[:,None],idx])
        output = rng.normal(size=(2,3,2,128)).astype("f")
        pools = np.array([[0,1,2],[1,2,5]])
        clock = np.array([6,9])
        actual = s.features(proxy, np.arange(2), clock, pools, output)
        projector = SimpleNamespace(d_in=128, project_inputs=lambda z, detach: z)
        for i, t in enumerate(clock):
            ref = build_action_features(projector, torch.tensor(output[i]),
                                        torch.tensor(x[i,pools[i]]),torch.tensor(x[i,t-3:t+1]),
                                        torch.tensor(t-pools[i]))
            torch.testing.assert_close(actual[i], ref)

    def test_retrieval(self):
        torch.manual_seed(10)
        bank = s.UtilityBank(torch.randn(140,3,513),torch.randn(140,3))
        queries = torch.randn(12,3,513)
        for q, got in zip(queries, s.Index(bank).retrieve(queries)):
            ref = bank.retrieve(q)
            for key in ("mean_cost", "standard_error", "mean_similarity"):
                torch.testing.assert_close(getattr(got,key), getattr(ref,key), atol=1e-6, rtol=1e-5)

    def test_rollout(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"costs").mkdir()
            rows = np.arange(2)
            src = SimpleNamespace(train=rows, q=np.array([38,40]), pack=d/"pack.npz")
            anchors = np.array([6,9])
            pools = np.array([[0,1,2],[1,3,5]])
            for t in range(6,41):
                n = (t-4)*(t-3)//2
                a = torch.arange(n,dtype=torch.float32).expand(2,2,n).transpose(1,2)
                torch.save(a, d/"costs"/f"{t}.pt")
            results, _ = s.rollouts(src, rows, anchors, pools, np.array([[2,1,0],[13,11,4]]))
            for mode, costs in results.items():
                for i in rows:
                    for first in range(3):
                        pair = list(pools[i])
                        pair.pop(first)
                        total = 0
                        for j in range(32):
                            t = int(anchors[i]) + j
                            if j:
                                pair.append(t-4)
                                pair.pop(int(s.draws([i], [t], s.REFERENCE, mode)[0,0]))
                            total += pair[1]*(pair[1]-1)//2+pair[0]
                        self.assertAlmostEqual(float(costs[i,first]), total/32)

    def test_no_future_during_selection(self):
        torch.manual_seed(17)
        x = np.random.default_rng(8).normal(size=(3,35,128)).astype("f")
        def predict(rows,t,pair):
            self.assertTrue((pair <= t-4).all())
            return x[rows[:,None,None],pair]
        def obs(rows,idx,t):
            self.assertTrue((idx <= t).all())
            return x[rows[:,None],idx]
        src = SimpleNamespace(val=np.arange(3), q=np.array([29,30,32]), predict=predict, obs=obs)
        basis = SlowPredictiveBasis(torch.eye(128)[:,:32], torch.ones(32), 1,32,.001)
        bank = s.Index(s.UtilityBank(torch.randn(72,3,513),torch.randn(72,3)))
        control,_ = s.deploy(src,17,None,None,None)
        selected, counts = s.deploy(src,17,bank,basis,16)
        np.testing.assert_array_equal(control[:,:16],selected[:,:16])
        self.assertEqual(counts["eligible"], counts["decisions"]-48)
        self.assertEqual(counts["candidate_calls"],3*counts["decisions"])


if __name__ == "__main__":
    unittest.main()
