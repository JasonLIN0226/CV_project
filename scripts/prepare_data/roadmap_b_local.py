"""Stage frozen training panels and selector snapshots for CPU-only B diagnostics."""
import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate.optimization_pusht_nodes import DP, EPOCHS, F
from scripts.train_scorer.optimization_pusht_warm import digest, load, write_json


STUDY = 'optimization_h200_20261212'
BASE = Path('runs') / STUDY
EXPORT = Path('build/roadmap_b_local')
SEEDS = (17, 29, 43)
ARMS = ('B1', 'B2', 'B3', 'B4', 'delay_increasing', 'delay_shuffled')
DEFAULT_KEYS = (0, 11, 12, 13, 14, 15, 16, 17)


def identity(i):
    variant = ('v5b', 'v5c')[(i // 3) % 2]
    seed, actor = SEEDS[i // 6], SEEDS[i % 3]
    return variant, seed, actor, Path(variant) / f'reader_{seed}' / f'actor_{actor}'


def save(folder, name, payload):
    path = folder / name
    F.atomic_save(payload, path)
    record = dict(file=name, bytes=path.stat().st_size, sha256=digest(path))
    print(record, flush=True)
    return record


def panel_inputs(args, folder, meta_key):
    _, _, directory, data, d, train, _, meta = load(args)
    families = data['family']
    ix = train[np.isin(families[train], np.unique(families[train])[:24])]
    if len(ix) != 72 or not np.all(np.unique(families[ix], return_counts=True)[1] == 3):
        raise ValueError('Expected 24 training families of three')
    slim = {k: d[k][ix].contiguous() for k in ('p', 'q', 'actions')}
    costs = DP.tables(directory, data, torch.device('cpu'))
    prices = {t: v[ix].contiguous() for t, v in costs.items() if t <= int(slim['q'].max())}
    record = save(folder, meta_key+'.pt', dict(
        d=slim, costs=prices, ids=data['id'][ix].tolist(), family=families[ix].tolist(),
        marker=torch.as_tensor(data['marker'][ix]), train_indices=ix.tolist(),
        reader_sha256=meta['reader_sha256']))
    return dict(**record, reader_sha256=meta['reader_sha256'])


def snapshots(args, key, obj, arm, wm_hash, folder):
    name = f'{arm}_{obj}'
    receipt = BASE / key / (name+'.json')
    fit = json.loads(receipt.read_text())
    if ((fit['variant'], fit['reader'], fit['actor']) != (args.version, args.seed, args.actor)
            or fit['reader_sha256'] != wm_hash or fit['updates'] != 1350
            or fit['gpu'] != 'NVIDIA H200' or len(fit['history']) != 31):
        raise ValueError(f'Invalid fit {receipt}')
    root = args.artifacts / key
    if arm.startswith('delay_'):
        if fit['arm'] != arm[6:] or fit['objective'] != obj:
            raise ValueError(f'Mismatched delay schedule {receipt}')
    else:
        if not fit['complete'] or (fit['metadata']['arm'], fit['metadata']['objective']) != (arm, obj):
            raise ValueError(f'Mismatched fit {receipt}')
    raw = {e: (root / name / f'epoch_{e:02d}.pt').read_bytes() for e in EPOCHS}
    if arm in ('B3', 'B4'):
        warm = root / f'warm_{obj}.pt'
        if digest(warm) != fit['metadata']['teacher']:
            raise ValueError('Initial checkpoint identity mismatch')
        start = torch.load(warm, weights_only=True, map_location='cpu')
        initial = torch.load(io.BytesIO(raw[0]), weights_only=True, map_location='cpu')
        torch.testing.assert_close(initial, start, atol=0, rtol=0)
    entry = save(folder, '_'.join((*key.parts, name))+'.pt', raw)
    return dict(**entry, receipt_sha256=digest(receipt), fit_job=fit['job'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keys', nargs='+', type=int, choices=range(18), default=DEFAULT_KEYS)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=['B3'])
    args = parser.parse_args()
    job = os.environ['SLURM_JOB_ID']
    if torch.cuda.is_available():
        raise RuntimeError('CPU staging only')
    folder = EXPORT / job
    folder.mkdir(parents=True, exist_ok=False)
    scratch = Path(os.environ['BM_SCRATCH'])
    args.work = scratch / 'reproduction/pusht_feedback_20261211'
    args.data_root = scratch / 'pusht'
    args.artifacts = scratch / 'reproduction' / STUDY
    args.out = BASE
    panels, fits = {}, {}
    for i in args.keys:
        args.version, args.seed, args.actor, key = identity(i)
        panel = f'{args.version}_{args.seed}'
        if panel not in panels:
            panels[panel] = panel_inputs(args, folder, panel)
        for arm in args.arms:
            for obj in ('terminal', 'dense'):
                result = snapshots(args, key, obj, arm, panels[panel]['reader_sha256'], folder)
                fits[f'{i}_{arm}_{obj}'] = dict(**result, panel=panel, index=i, arm=arm, objective=obj)
    write_json(folder / 'manifest.json', dict(stage_job=job, study=STUDY, panels=panels, fits=fits))
    print('Staged', len(panels), 'panels and', len(fits), 'fits', flush=True)


if __name__ == '__main__':
    main()
