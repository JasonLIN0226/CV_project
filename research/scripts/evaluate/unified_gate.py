"""Replay Gate controls on the held-out scenes shared with sampled retention.

Run after scripts.train_scorer.unified_gate_prepare. Evaluate every pre-existing
recurrent compressor restart, including failed restarts. No fitting or selection.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from bounded_memory.data.io import file_hash, read_json, require_sha256, write_json, write_npz
from bounded_memory.environments.gate.protocol import HORIZONS, SEEDS, predict_selection
from bounded_memory.methods.pacc import gate as recurrent
from bounded_memory.methods.pacc.compressor import Compressor
from scripts.train_scorer.unified_gate import SPLITS, _assets, _holdout, paths


SWEEP = 'gate_seed_sweep_20261124'
RESTARTS = tuple(range(1, 11))


def compressor(seed, restart, root, device):
    folder = Path(os.environ['BM_SCRATCH'])/'reproduction'/SWEEP/'gate/sweep/checkpoints'
    ckpt = folder/f'pacc_recurrent_seed{seed}_t{restart}_cpu.pt'
    state = torch.load(ckpt, weights_only=True, map_location='cpu')
    expected = dict(seed=restart, variant='recurrent', steps=3000, batch=64, lr=.0003,
                    width=128, layers=2, train_episodes=1024, device='cpu', tag=str(root))
    if json.loads(state['identity']) != expected or int(state['step']) != 3000:
        raise ValueError(f'Wrong compressor checkpoint for {seed}/{restart}')
    archive = Path(os.environ.get('BM_REPO', '.'))/'runs'/SWEEP/'gate/sweep'
    log = archive/f'pacc_recurrent_t{restart}_seed{seed}.json'
    record = read_json(log)
    result = record['info']['pacc_recurrent']
    if (record['seed'] != seed or record['info']['train_seed'] != restart or
            result['loss_last'] != state['curve'][-1] or result['loss_first'] != state['curve'][0]):
        raise ValueError(f'Compressor does not match the original training log at {log}')
    net = Compressor(128)
    net.load_state_dict(state['compressor'], strict=True)
    return net.eval().requires_grad_(False).to(device), dict(checkpoint=file_hash(ckpt), log=file_hash(log))


def metrics(decoder, episodes, pred):
    target = np.stack([e.z[[e.q+h for h in HORIZONS]] for e in episodes])
    classes = np.stack([e.classes[[e.q+h for h in HORIZONS]] for e in episodes])
    if pred.shape != target.shape or not np.isfinite(pred).all():
        raise ValueError('Invalid Gate predictions')
    accuracy = ((decoder.predict(pred)[..., 0] > 0) == (classes > 0)).astype(np.float64)
    mse = np.square(pred-target).mean(-1, dtype=np.float64)
    return dict(route_accuracy=accuracy.mean(1), route_accuracy_3=accuracy[:, 0],
                route_accuracy_6=accuracy[:, 1], risk=mse.mean(1), mse_3=mse[:, 0], mse_6=mse[:, 1])


@torch.inference_mode()
def main(seed, device):
    root, work = paths()
    out = Path('runs/unified_retention_20261220/baselines/gate/both')/str(seed)
    if (out/'scores.json').exists():
        raise FileExistsError(out)
    ref = read_json(work/'reference.json')
    require_sha256(work/'manifest.json', ref['holdout'], 'Gate holdout')
    info = ref['seeds'][str(seed)]
    path = require_sha256(work/f'reference_{seed}.npz', info['sha256'], 'Gate frozen selectors')
    with np.load(path, allow_pickle=False) as f:
        scores = {key:f[key] for key in f.files}
    assets = _assets(device)
    if assets.predictor_sha256[seed] != info['predictor']:
        raise ValueError('Frozen world model differs across methods')
    eps = _holdout(assets, tuple(SPLITS))
    model = assets.predictor(seed)
    np.testing.assert_array_equal(scores['row'], np.arange(len(eps))+len(assets.split('train')))
    np.testing.assert_array_equal(scores['steps'], [e.candidates-2 for e in eps])
    np.testing.assert_array_equal(scores['group'], np.repeat(np.arange(512, 512+128), 2))
    sources = dict(holdout=ref['holdout'], reference=info['sha256'], predictor=info['predictor'],
                   script=file_hash(__file__), adapter=ref['adapter'])

    for name, selected in (('full', [list(range(e.candidates)) for e in eps]),
                           ('recent', [[] for e in eps])):
        pred = predict_selection(model, eps, selected, device, chunk=128)
        scores.update({f'{name}_{k}':v for k,v in metrics(assets.decoder, eps, pred).items()})

    attempts, checkpoints = [], {}
    for restart in RESTARTS:
        net, checkpoints[restart] = compressor(seed, restart, root, device)
        pred, _ = recurrent.predict(model, net, eps, device, variant='recurrent', chunk=128)
        results = metrics(assets.decoder, eps, pred)
        attempts.append(results)
        print('Gate compressor', seed, restart, float(results['route_accuracy'].mean()), flush=True)
    raw = {k:np.stack([trial[k] for trial in attempts]) for k in attempts[0]}
    scores.update({f'compressor_{k}':v.mean(0) for k,v in raw.items()})
    write_npz(out/'compressor_restarts.npz', **raw, restarts=np.asarray(RESTARTS), row=scores['row'])
    write_npz(out/'records.npz', **scores)
    means = {n:{k:float(v[scores['steps']==n-2].mean()) for k,v in scores.items()
                if v.ndim == 1 and k not in ('row', 'group', 'steps')} for n in SPLITS}
    write_json(out/'scores.json', dict(seed=seed, variant='both', device=str(device),
               job=os.getenv('SLURM_JOB_ID'), env='gate', sources=sources, checkpoints=checkpoints,
               means=means, records=file_hash(out/'records.npz'),
               compressor_restarts=file_hash(out/'compressor_restarts.npz')))
    print('Gate baselines', seed, means, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    main(args.seed, torch.device(args.device))
