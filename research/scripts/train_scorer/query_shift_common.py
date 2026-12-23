"""Shared data and frozen world models for the PushT timing audit."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from scripts.train_scorer import acquisition_pusht_crossover as X
from scripts.train_scorer.optimization_pusht_warm import write_json

A, TASKS = X.A, X.W.TASKS
CLOCKS = 'acquisition_crossover_20261212'
CONDITIONS = ('final', 'balanced', 'uniform', 'exposure', 'allpca', 'replica')


def parser():
    p = argparse.ArgumentParser()
    for k in ('work', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--task', type=int, choices=range(6), required=True)
    p.add_argument('--condition', choices=CONDITIONS, required=True)
    return p


def storage(args):
    return Path(os.environ.get('PUSHT_WORK_ROOT', args.work))/args.out.name


def archive_root(args):
    return Path(os.environ.get('PUSHT_ARCHIVE_RUNS', args.out.parent))


def paths(args):
    version, seed = TASKS[args.task]
    suffix = Path(version)/str(seed)/args.condition
    return storage(args)/suffix, args.out/suffix


def read(file):
    return json.loads(file.read_text())


def inputs(args, split, device):
    if split not in ('train', 'validation'):
        raise ValueError(split)
    version, seed = TASKS[args.task]
    source = args.work/X.T.SOURCE/version
    archive = archive_root(args)/X.T.SOURCE/version
    original = read(archive/'inputs.json')
    file = source/(split+'.pt')
    if A.sha(file) != original[split]['sha256'] or A.sha(source/'bases.pt') != original['basis_sha256']:
        raise ValueError('Unexpected input tensors')
    d = (A.read_train if split == 'train' else A.load)(file, device)
    if split == 'validation':
        groups = read(source/'groups.json')
        if groups != read(archive/f'reader_{seed}.json')['families'] or len(groups) != 96:
            raise ValueError('Episode order')
    if args.condition == 'allpca':
        pca = storage(args)/version/'projection'
        receipt = read(pca/'manifest.json')
        def checked(name):
            if A.sha(pca/name) != receipt['files'][name]:
                raise ValueError(name)
            return A.load(pca/name, device)
        b, y = checked('bases.pt'), checked(split+'_clocks.pt')
        rows = torch.arange(len(d['q']), device=device)
        for field in ('y', 'squared'):
            d[field] = y[field][rows, d['q']]
            if split == 'validation':
                d[field+'_control'] = y[field][rows, d['q']-20]
    else:
        b = A.load(source/'bases.pt', device)
        y, _ = X.targets(argparse.Namespace(work=args.work, out=archive_root(args)/CLOCKS),
                         version, split, d, device)
    return d, y, b


def frozen(weights, key, device):
    m = A.Reader(adapter=key != 'recent')
    m.load_state_dict(weights[key], strict=True)
    return m.to(device).eval().requires_grad_(False)


def weights(args, device):
    folder, out = paths(args)
    receipt = read(out/'world.json')
    if A.sha(folder/'reader.pt') != receipt['sha256']:
        raise ValueError('Changed world model')
    return A.load(folder/'reader.pt', device)


def load(args, split, device):
    d, y, b = inputs(args, split, device)
    m = weights(args, device)
    return (d, y, b, frozen(m, 'recent', device), frozen(m, 'full', device),
            A.SEEDS[TASKS[args.task][1]], paths(args)[0])


def save(args, stage, methods, meta):
    folder, out = paths(args)
    version, seed = TASKS[args.task]
    for key, row in methods.items():
        for metric in ('early','terminal'):
            a = np.asarray(row[metric])
            if a.shape != (96,) or not np.isfinite(a).all() or a.min() < 0:
                raise ValueError((stage, key, metric, a.shape))
    write_json(out/f'{stage}.json', dict(version=version, seed=seed, actor=A.SEEDS[seed],
        condition=args.condition, job=os.environ.get('SLURM_JOB_ID'), world=A.sha(folder/'reader.pt'),
        stage=stage, methods=methods, meta=meta))
    print('Saved', out, stage, list(methods), flush=True)
