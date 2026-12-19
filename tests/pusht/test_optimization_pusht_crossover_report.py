"""Synthetic crossover grids, matched scores and receipt checks."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.aggregate_results import optimization_pusht_crossover as R


class TestCrossover(unittest.TestCase):
    def test_effects_distinguish_start_feedback_and_interaction(self):
        gains = {pair: x for pair, x in zip(R.GRID, [2, 3, 4, 9])}
        self.assertEqual(R.effects(gains), dict(objective_at_terminal=1, objective_at_dense=5,
                                               start_at_terminal=2, start_at_dense=6,
                                               objective=3, start=4, interaction=4))

    def test_paired_family_and_seed_reductions(self):
        raw = []
        for seed in (0, 1):
            run = {}
            for i, pair in enumerate(R.GRID):
                error = np.arange(96) + 100 * seed
                ce = np.broadcast_to(error[:, None], (96, len(R.C.METRICS)))
                run[pair] = dict(B0=ce + 1, CE=ce, DP=ce - i)
            raw.append(run)
        draws = np.random.default_rng(0).integers(0, 32, (20, 32))
        report = R.summarize(raw, draws)
        cell = report['cells']['dense_dense']
        self.assertEqual(cell['CE']['final']['by_seed'], [47.5, 147.5])
        self.assertEqual(cell['CE']['final']['by_family'][0], 51.)
        self.assertEqual(cell['CE_minus_DP']['final']['ci95'], [3., 3.])
        self.assertEqual(cell['B0_minus_DP']['final']['mean'], 4.)
        self.assertEqual(report['effects']['interaction']['final']['ci95'], [0., 0.])
        self.assertEqual(report['effects']['objective']['final']['ci95'], [1., 1.])
        self.assertEqual(report['effects']['start']['final']['ci95'], [2., 2.])
        self.assertEqual(report['gain_over_start']['DP']['objective']['final']['ci95'], [1., 1.])
        self.assertEqual(report['gain_over_start']['CE']['objective']['final']['ci95'], [0., 0.])
        del raw[0]['terminal', 'dense']
        with self.assertRaises(KeyError):
            R.summarize(raw, draws)

    def test_verified_pair_and_invalid_receipts(self):
        common = dict(variant='v5b', reader=17, actor=29, train=2880, validation=96, complete=True,
                      reader_sha256='a'*64, torch='cpu', seconds=1., job='123', cpus=6)
        key = Path('v5b/reader_17/actor_29')
        zero = np.zeros((96, 5, 3)).tolist()
        scores = dict(**common, ids=R.C.IDS, family=R.C.FAMILIES, final=zero,
                      evaluation=['train_temperature', '1', '0.3', '0.1', 'greedy'],
                      columns=['terminal', 'early', 'retention'])
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(out=Path(tmp) / 'cross')
            base = Path(tmp) / 'optimization_pusht_20261212' / key
            base.mkdir(parents=True)
            for start, obj in R.GRID:
                out = args.out / key / f'from_{start}'
                out.mkdir(parents=True, exist_ok=True)
                teacher = ('b' if start == 'terminal' else 'c') * 64
                warm = dict(**common, objective=start, states=[100], sha256=teacher)
                (base / f'warm_{start}.json').write_text(json.dumps(warm))
                meta = dict(start=start, objective=obj, teacher=teacher)
                ce = dict(**scores, **meta, arm='B0_more', replay_verified=True, records=100, dp_steps=1350,
                          initial=zero, state_sha256='d'*64, record_sha256=('e' if obj == 'terminal' else 'f')*64,
                          pool_mac=5, pools=10, target_mac=50, actual_mac=50, updates=1, sha256='1'*64,
                          history=[dict(pools=10, updates=1)])
                (out / f'B0_more_{obj}.json').write_text(json.dumps(ce))
                dp = dict(**scores, metadata=dict(**meta, arm='B3'), updates=1350,
                          history=[dict(tau=1., epoch=i) for i in range(31)])
                raw = json.dumps(dp).encode()
                (out / f'B3_{obj}.json').write_bytes(raw)
                cpu = dict(**scores, **meta, arm='B3', sha256='2'*64, source_sha256=hashlib.sha256(raw).hexdigest())
                (out / f'B3_{obj}_cpu.json').write_text(json.dumps(cpu))
            result, _ = R.read_pair(args, 'v5b', 17, 29)
            self.assertEqual(set(result), set(R.GRID))
            supervised, _ = R.read_pair(args, 'v5b', 17, 29, ce_only=True)
            for pair in R.GRID:
                np.testing.assert_array_equal(supervised[pair]['CE'], result[pair]['CE'])
            for k, v in [('teacher', 'b'*64), ('state_sha256', '0'*64), ('record_sha256', 'e'*64),
                         ('target_mac', 1000), ('ids', R.C.IDS[::-1])]:
                (out / 'B0_more_dense.json').write_text(json.dumps({**ce, k: v}))
                with self.subTest(field=k), self.assertRaises(ValueError):
                    R.read_pair(args, 'v5b', 17, 29)
            (out / 'B0_more_dense.json').write_text(json.dumps(ce))
            (out / 'B3_dense.json').write_bytes(raw + b' ')
            with self.assertRaisesRegex(ValueError, 'source_sha256'):
                R.read_pair(args, 'v5b', 17, 29)


if __name__ == '__main__':
    unittest.main()
