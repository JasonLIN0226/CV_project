"""Small CPU checks for the frozen-panel transfer and replay."""
import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.evaluate import roadmap_b_local as local
from scripts.prepare_data import roadmap_b_local as stage


class LocalB(unittest.TestCase):
    def test_bundle_and_parity(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            base = Path(tmp) / 'canonical'
            output = Path(tmp) / 'replay'
            with patch.object(stage, 'BASE', base), patch.object(local, 'BASE', base), \
                    patch.object(local, 'OUT', output), patch.object(stage.F.R, 'Scorer',
                    lambda ctor=stage.F.R.Scorer: ctor(hidden=8)):
                self.exercise(Path(tmp), base)

    def exercise(self, folder, base):
        torch.manual_seed(7)
        version, seed, actor, key = stage.identity(0)
        args = argparse.Namespace(version=version, seed=seed, actor=actor, artifacts=folder/'states')
        (base / key).mkdir(parents=True)
        n = 75
        train = np.arange(n)[::-1].copy()
        d = dict(q=torch.arange(n) % 3 + 6, actions=torch.randn(n, 9, 2), p=torch.randn(n, 9, 128))
        marker = np.zeros((n, 9), dtype=bool)
        marker[:, 2] = True
        data = dict(family=np.repeat(np.arange(25), 3), id=np.arange(n), marker=marker)
        costs = {t: torch.rand(n, math.comb(t-3, 2)) for t in (6, 7, 8)}
        inputs = (None, None, None, data, d, train, None, dict(reader_sha256='wm'))
        with patch.object(stage, 'load', return_value=inputs), patch.object(stage.DP, 'tables', return_value=costs):
            rec = stage.panel_inputs(args, folder, 'native')
        manifest = dict(stage_job='synthetic', panels={'native': rec})
        rows = torch.arange(71, -1, -1)
        model = stage.F.R.Scorer().eval()
        for obj in ('terminal', 'dense'):
            name = f'B3_{obj}'
            root = args.artifacts / key
            (root / name).mkdir(parents=True)
            warm = root / f'warm_{obj}.pt'
            torch.save(model.state_dict(), warm)
            metadata = dict(arm='B3', objective=obj, teacher=stage.digest(warm))
            fit = dict(variant=version, reader=seed, actor=actor, reader_sha256='wm', job='fit',
                       updates=1350, gpu='NVIDIA H200', complete=True, history=[{}]*31, metadata=metadata)
            stage.write_json(base / key / f'{name}.json', fit)
            previous = initial = None
            history = []
            for epoch in local.EPOCHS:
                torch.save(model.state_dict(), root / name / f'epoch_{epoch:02d}.pt')
                result, previous = local.panel(model, d, costs, rows, torch.as_tensor(marker)[rows],
                                               obj == 'dense', 1., previous, initial, parameter_gradient=True)
                if initial is None:
                    initial = previous
                history.append(dict(epoch=epoch, tau=1., **result))
            ref = dict(variant=version, reader=seed, actor=actor, reader_sha256='wm', job='cpu',
                       ids=rows.tolist(), family=data['family'][rows].tolist(), train=2880,
                       validation=96, history=history)
            stage.write_json(base / key / f'{name}_nodes.json', ref)
            info = stage.snapshots(args, key, obj, 'B3', 'wm', folder)
            spec = dict(**info, index=0, arm='B3', objective=obj, panel='native')
            path = local.replay(folder, manifest, spec, True)
            replay = json.loads(path.read_text())
            self.assertEqual(len(replay['gradient_checks']), 2)
            self.assertEqual(max(replay['parity']['max_abs_difference'].values()), 0.)
            self.assertEqual(path, local.replay(folder, manifest, spec, True))
            with self.assertRaisesRegex(ValueError, 'changed bundle'):
                local.read_bundle(folder, {**info, 'sha256': 'changed'})


if __name__ == '__main__':
    unittest.main()
