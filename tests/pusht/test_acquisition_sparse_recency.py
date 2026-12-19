import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_recency as R


class ScoreFrame(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_sizes = []

    def forward(self, x):
        self.pool_sizes.append(len(x))
        return x[:, 0]


def trace(d, name, head, reserve):
    return [[s[0] for s in states] for states in R.stream(R.observations(d, 0), name, head, reserve)]


class CausalReservationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(324)
        self.data = dict(p=torch.randn(1, 22, R.A.RANK), actions=torch.randn(1, 33, 2), q=torch.tensor([21]))
        self.heads = dict(pafu_write=R.P.O.pafu.SalienceHead(3*R.A.RANK).eval(),
                          pafu_rescore=R.P.O.pafu_repo.SalienceStudent(5*R.A.RANK+1).eval())

    @torch.inference_mode()
    def test_unconstrained_stream_matches_archived_policy_at_every_overflow(self):
        episode = R.P.views(self.data)[0]
        for name, head in self.heads.items():
            expected = R.P.replay(name, head, episode)
            self.assertEqual(trace(self.data, name, head, False)[2:], expected)
            for reserve in (False, True):
                idx, memory, work = R.select(self.data, name, head, reserve)
                self.assertEqual(idx.tolist(), [trace(self.data, name, head, reserve)[-1]])
                self.assertEqual(work["overflows"], len(expected))
                self.assertEqual(memory.shape, (1,2,R.A.RANK+3))

    @torch.inference_mode()
    def test_arrival_reserved_even_when_worse_then_can_be_promoted(self):
        self.data["q"][0] = 8
        self.data["p"][0,:5,0] = torch.tensor([2., 1., -3., 4., -1.])
        for name in self.heads:
            head = ScoreFrame().eval()
            kept = trace(self.data, name, head, True)
            self.assertEqual(kept, [[0], [0,1], [0,2], [0,3], [3,4]])
            self.assertEqual(head.pool_sizes, [1]*5 if name == "pafu_write" else [3]*3)
            self.assertEqual(trace(self.data, name, head, False)[2], [0,1])

    @torch.inference_mode()
    def test_ties_and_changed_suffix(self):
        changed = {k:v.clone() for k,v in self.data.items()}
        changed["p"][:,13:] += 50.
        changed["actions"] *= -200.
        changed["q"][0] = 18
        for name, head in self.heads.items():
            original = trace(self.data, name, head, True)
            before = trace(changed, name, head, True)
            self.assertEqual(original[:13-R.A.R], before[:13-R.A.R])
            for p in head.parameters():
                p.zero_()
            tied = trace(self.data, name, head, True)
            self.assertEqual(tied[1:], [[k-1,k] for k in range(1,len(tied))])

    def test_irreversible_reservation(self):
        self.assertTrue(R.legal((2,8), (2,9), 9, True))
        self.assertTrue(R.legal((2,8), (8,9), 9, True))
        self.assertFalse(R.legal((2,8), (1,9), 9, True))
        self.assertFalse(R.legal((2,8), (2,8), 9, True))
        self.assertFalse(R.legal((2,8), (9,9), 9, True))

    def test_unconditional_paired_rates(self):
        base = dict(count=[2]*48 + [0]*48, horizon=[[2., 6.]]*96)
        changed = dict(count=[1]*48 + [0]*48, horizon=[[1., 3.]]*48 + [[2., 6.]]*48)
        entries = dict.fromkeys(R.MODIFIED, base)
        entries.update(dict.fromkeys(R.MODIFIED.values(), changed))
        with patch.object(R.G, "WEIGHTS", np.array([np.arange(32)])):
            out = R.summarize([entries]*3, ())
        diff = out["differences"]["write_latest"]["pafu_write"]
        self.assertEqual(diff["zero"]["mean"], 0.)
        self.assertEqual(diff["one"]["mean"], .5)
        self.assertEqual(diff["two"]["mean"], -.5)
        self.assertEqual(diff["mse"]["mean"], -1.)


if __name__ == "__main__":
    unittest.main()
