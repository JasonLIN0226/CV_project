"""Synthetic trace checks for post-fit marker survival."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.aggregate_results import acquisition_sparse_survival as S


def trace(pairs, family="a", padding=0):
    stop = S.FIRST+len(pairs)-1
    info = S.event(pairs+[[-1,-1]]*padding, [2,3,4], stop, pairs[-1],
                   [stop-t for t in pairs[-1]])
    return dict(family=family, **info)


class SurvivalTest(unittest.TestCase):
    def test_replacements_and_irreversible_loss(self):
        row = trace([[0,2], [0,3], [3,4], [4,5], [5,6], [5,6]], padding=3)
        self.assertEqual(row["last_offer"], 8)
        self.assertEqual(row["first_absent"], 2)
        self.assertEqual(row["frame_first_absent"], [1,2,2])
        self.assertEqual(row["admitted"], [True, True, True])
        self.assertEqual(row["final_count"], 0)
        self.assertEqual(row["follow_up"], 3)

    def test_late_admission_and_right_censoring(self):
        row = trace([[0,1], [0,1], [0,4], [0,4]])
        self.assertEqual(row["admitted"], [False,False,True])
        self.assertIsNone(row["first_absent"])
        self.assertEqual(row["frame_first_absent"], [0,0,None])
        self.assertEqual(row["final_count"], 1)
        double = trace([[0,2],[2,3],[2,3]])
        self.assertEqual(double["final_count"], 2)
        self.assertIsNone(double["first_absent"])

    def test_never_admitted(self):
        row = trace([[0,1]]*5)
        self.assertEqual(row["first_absent"], 0)
        agg = S.summary([row], np.zeros((4,1),dtype=int))
        self.assertEqual(agg["never_admitted"]["rate"], 1.)
        self.assertIsNone(agg["final_given_admission"]["rate"])
        self.assertIsNone(agg["final_given_admission"]["ci"])
        self.assertIsNone(agg["landmarks"]["4"]["rate"])
        json.dumps(agg, allow_nan=False)

    def test_reject_recovery_future_order_and_padding(self):
        bad = [
            [[0,2],[0,3],[2,3]],
            [[0,1],[0,1],[0,1],[0,4]],
            [[0,3],[0,3],[0,3]],
            [[1,0],[0,1],[0,1]],
            [[0,0],[0,1],[0,1]],
        ]
        for pairs in bad:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                trace(pairs)
        for marks, kept, age, pad in (([2,3,5],[0,1],[8,7],[-1,-1]),
                                      ([2,3,4],[0,2],[8,6],[-1,-1]),
                                      ([2,3,4],[0,1],[7,6],[-1,-1]),
                                      ([2,3,4],[0,1],[8,7],[0,1])):
            with self.assertRaises(ValueError):
                S.event([[0,1]]*3+[pad], marks, 8, kept, age)

    def test_lag_denominators_and_cluster_resampling(self):
        censor = trace([[0,2],[0,2],[0,2]], "a")
        missed = trace([[0,1]]*4, "a")
        later = trace([[0,1],[0,3],[0,3],[0,3],[0,6]], "b")
        draws = np.array([[0,0], [1,1], [0,1], [1,0]])
        agg = S.summary([censor, missed, later, later], draws)
        self.assertEqual(agg["lag_curve"][0]["observed"], 4)
        self.assertEqual(agg["lag_curve"][0]["right_censored"], 1)
        self.assertEqual(agg["lag_curve"][1]["observed"], 3)
        self.assertEqual(agg["lag_curve"][1]["rate"], 2/3)
        self.assertEqual(agg["lag_curve"][1]["given_admission"], 1.)
        self.assertEqual(agg["lag_curve"][2]["first_absent"], 2)
        self.assertEqual(agg["final"]["rate"], .25)
        self.assertEqual(agg["final_given_admission"]["rate"], 1/3)
        np.testing.assert_allclose(agg["final"]["ci"], [.01875,.48125])

    def test_incomplete_grid_cannot_open_marker_sources(self):
        with patch.object(S.Path, "is_file", return_value=False), patch.object(S, "reference") as reference:
            with self.assertRaises(FileNotFoundError):
                S.analyze(("mixed16",))
            reference.assert_not_called()
        with self.assertRaises(ValueError):
            S.analyze(("../other",))

    def test_fit_receipt_uses_nested_counts_and_all_epochs(self):
        cumulative = [dict(updates=45*i, paths=2880*4*i) for i in range(1,31)]
        info = dict(counts=cumulative[-1].copy(), cumulative=cumulative, sampled_paths=4, curve=[.1]*30)
        S.check_schedule(info, 4)
        with self.assertRaises(ValueError):
            S.check_schedule(dict(info, cumulative=cumulative[:-1]), 4)
        with self.assertRaises(ValueError):
            S.check_schedule(dict(info, updates=1350, counts=dict(info["counts"], updates=1)), 4)
        cumulative[5]["updates"] -= 1
        with self.assertRaises(ValueError):
            S.check_schedule(info, 4)

    def test_saved_trace_alignment(self):
        families = [str(i//3) for i in range(96)]
        ref = dict(ids=[str(i) for i in range(96)], q=[8]*96, families=families,
                   markers=[[2,3,4]]*96, development={"queries":288})
        counts = dict(paths=96, active_decisions=288, reader_calls=288, base_calls=288)
        scores = dict(q=ref["q"], kept=[[0,1]]*96, age=[[8,7]]*96, retained=[[[0,1]]*3]*96,
                      counts=counts)
        record = dict(families=families, development=ref["development"], scores=scores)
        self.assertEqual(len(S.events(record, ref, 17)), 96)
        with self.assertRaises(ValueError):
            S.events(dict(record, families=families[::-1]), ref, 17)
        with self.assertRaises(ValueError):
            S.events(dict(record, scores=dict(scores, q=[9]*96)), ref, 17)


if __name__ == "__main__":
    unittest.main()
