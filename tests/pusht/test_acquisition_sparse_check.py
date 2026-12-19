"""Independent forecast replay checks on synthetic data, without reading fit receipts."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from scripts.aggregate_results import acquisition_sparse_check as replay

A = replay.A


@torch.no_grad()
def fixture():
    q = torch.tensor([27, 29])
    val = dict(q=q, p=torch.randn(2, 30, A.RANK), actions=torch.randn(2, 41, 2))
    width = A.RANK+4
    basis = dict(basis=torch.eye(width, A.RANK), offset=torch.randn(2, width))
    target = torch.randn(2, 30, 2, width)
    residual = target-basis['offset']
    stats = dict(y=residual @ basis['basis'], squared=residual.square().sum(-1))
    val['target'] = target[torch.arange(2), q]
    val['target_control'] = target[torch.arange(2), q-20]
    base, adapter = A.Reader(), A.Reader(True)
    torch.nn.init.normal_(adapter.head[-1].weight, std=.1)
    model = A.F.R.Scorer()
    history = torch.full((2, 24, 2), -1)
    mse = torch.zeros(2, 24, 2)
    for i, last in enumerate(q):
        row = torch.tensor([i])
        memory = [0, 1]
        for t in range(6, int(last)+1):
            time = torch.tensor([t])
            memory.append(t-4)
            delete = int(model(A.features(val, row, time, torch.tensor([memory]))).argmax())
            memory.pop(delete)
            pair = torch.tensor([memory])
            history[i, t-6] = pair[0]
            mask = torch.ones_like(pair, dtype=torch.bool)
            ctx = A.context(val, row, time)
            coeff = base(ctx)+adapter(ctx, A.slots(val, row, time, pair, mask), mask)
            estimate = coeff @ basis['basis'].T+basis['offset']
            mse[i, t-6] = (estimate[0]-target[i, t]).square().mean(1)
    final = mse[torch.arange(2), q-6].mean(1)
    early = (mse.sum((1, 2))/2-final)/(q-6)
    scores = dict(q=q.tolist(), retained=history.tolist(), mse=mse.tolist(), terminal=final.tolist(),
                  early=early.tolist(), mixed=((early+final)/2).tolist())
    return (val, stats, basis), (base, adapter), scores, model.state_dict()


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(51)

    def test_incomplete_grid_stops_before_validation(self):
        with patch.object(Path, 'is_file', side_effect=[True]*5+[False]), patch.object(replay, 'receipt') as read:
            with self.assertRaises(FileNotFoundError):
                replay.complete(['cold4'])
            read.assert_not_called()
        with self.assertRaises(ValueError):
            replay.complete(['cold4', 'cold4'])

    def test_actual_clocks_and_per_horizon_errors(self):
        data, models, scores, selector = fixture()
        audit = replay.replay(data, models, scores, selector)
        self.assertEqual(audit['queries'], 46)
        self.assertEqual(audit['full_target_clocks'], 4)
        self.assertTrue(audit['selector_replayed'])
        scores['mse'][0][9][1] += .01
        with self.assertRaisesRegex(ValueError, 'horizon'):
            replay.replay(data, models, scores)

    def test_changed_observed_target_or_greedy_pair(self):
        data, models, scores, selector = fixture()
        val, _, _ = data
        val['target_control'][0] += 1.
        with self.assertRaisesRegex(ValueError, 'earlier_full'):
            replay.replay(data, models, scores)
        scores['retained'][1][1] = [-1, -1]
        with self.assertRaisesRegex(ValueError, 'Greedy trace'):
            replay.replay(data, models, scores, selector)


if __name__ == '__main__':
    unittest.main()
