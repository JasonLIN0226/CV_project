"""Replay Gate controls on the original 96 validation pairs, using cached features only."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from bounded_memory.data.io import file_hash, write_json, write_npz
from bounded_memory.environments.gate.protocol import SEEDS, predict_selection
from bounded_memory.methods.deletion_cost.training import frozen_scorers
from bounded_memory.methods.sampled_risk import greedy_memory
from scripts.evaluate import unified_gate as replay
from scripts.train_scorer import unified_gate as gate


@torch.inference_mode()
def main(seed):
    device = torch.device('cpu')
    root, _ = gate.paths()
    out = Path('runs/unified_retention_20261220/baselines/gate/validation')/str(seed)
    if (out/'scores.json').exists():
        raise FileExistsError(out)
    assets = gate._assets(device)
    eps = assets.split('validation')
    if len(eps) != 192 or any(e.candidates != 25 for e in eps):
        raise ValueError('Expected the original 192 Gate validation episodes')
    data = gate.Gate(assets, seed, eps)
    rows = data.eval_ids
    scores = dict(row=rows.numpy(), group=data.groups[rows].numpy(), steps=data.steps[rows].numpy())
    np.testing.assert_array_equal(np.unique(scores['group'], return_counts=True)[1], np.full(96, 2))
    models, source = frozen_scorers(root.parent/'extracted/model', seed, device)
    sources = dict(predictor=assets.predictor_sha256[seed], scorer=source['sha256'],
                   adapter=file_hash(gate.__file__), script=file_hash(__file__),
                   compressor_script=file_hash(replay.__file__), feature_index=file_hash(root/'features/index.json'),
                   dataset=file_hash(root/'dataset/manifest.json'), decoder=file_hash(root/'probes/gate_state_decoder.npz'))

    for name, key in (('cost', 'deletion_cost_student'), ('similarity', 'attention_proxy_student')):
        def logits(ids, clock, pool):
            return models[key](data.features(ids, clock, pool))
        kept = greedy_memory(logits, rows, budget=data.budget, steps=23)
        values = data.metrics(rows, data.steps[rows]-1, kept)
        values.update(kept=kept, risk=(values['mse_3']+values['mse_6'])/2)
        scores.update({f'{name}_{k}':v.numpy() for k,v in values.items()})

    for name, selected in (('full', [list(range(e.candidates)) for e in eps]),
                           ('recent', [[] for _ in eps])):
        pred = predict_selection(data.model, eps, selected, device, chunk=128)
        scores.update({f'{name}_{k}':v for k,v in replay.metrics(assets.decoder, eps, pred).items()})

    attempts, checkpoints = [], {}
    for restart in replay.RESTARTS:
        net, checkpoints[restart] = replay.compressor(seed, restart, root, device)
        pred, _ = replay.recurrent.predict(data.model, net, eps, device, variant='recurrent', chunk=128)
        attempts.append(replay.metrics(assets.decoder, eps, pred))
        print('Gate validation compressor', seed, restart, flush=True)
    raw = {k:np.stack([trial[k] for trial in attempts]) for k in attempts[0]}
    scores.update({f'compressor_{k}':v.mean(0) for k,v in raw.items()})
    write_npz(out/'compressor_restarts.npz', **raw, restarts=np.asarray(replay.RESTARTS), row=scores['row'])
    write_npz(out/'records.npz', **scores)
    means = {25:{k:float(v.mean()) for k,v in scores.items()
                 if v.ndim == 1 and k not in ('row', 'group', 'steps')}}
    write_json(out/'scores.json', dict(seed=seed, variant='validation', device=str(device),
               job=os.getenv('SLURM_JOB_ID'), env='gate', sources=sources, checkpoints=checkpoints,
               means=means, records=file_hash(out/'records.npz'),
               compressor_restarts=file_hash(out/'compressor_restarts.npz')))
    print('Gate validation controls', seed, means, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    main(parser.parse_args().seed)
