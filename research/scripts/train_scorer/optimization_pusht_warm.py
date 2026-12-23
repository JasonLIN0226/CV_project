"""Cross reader and actor seeds without allowing either to choose the other's inputs."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root', 'work', 'artifacts', 'out'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--version', required=True, choices=('v5b', 'v5c'))
    for key in ('seed', 'actor'):
        parser.add_argument('--' + key, required=True, type=int, choices=(17, 29, 43))
    return parser


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False) + '\n')
    tmp.replace(path)


def load(args):
    directory, data, d, reader, bases, archive = F.get_data(args)
    trained = np.flatnonzero(data['split'] == 'train')
    val = np.flatnonzero(data['split'] == 'validation')
    if (len(trained), len(val), len(np.unique(data['family'][trained])),
            len(np.unique(data['family'][val]))) != (2880, 96, 960, 32):
        raise ValueError('Unexpected split')
    if np.intersect1d(data['family'][trained], data['family'][val]).size:
        raise ValueError('Family leakage')
    sha = digest(archive / 'predictors' / f'seed_{args.seed}.pt')
    if str(data['predictor_sha256'].item()) != sha:
        raise ValueError('Reader does not match the paired table')
    key = Path(args.version) / f'reader_{args.seed}' / f'actor_{args.actor}'
    root, out = args.artifacts / key, args.out / key
    for folder in (root, out):
        folder.mkdir(exist_ok=True, parents=True)
    meta = dict(variant=args.version, reader=args.seed, actor=args.actor, reader_sha256=sha,
                train=len(trained), validation=len(val), torch=str(torch.__version__),
                host=platform.node(), job=os.environ.get('SLURM_JOB_ID'), cpus=torch.get_num_threads())
    return root, out, directory, data, d, trained, val, meta


def warm(args, return_terminal=False):
    root, out, directory, data, d, ids, _, meta = load(args)
    if d['q'].device.type != 'cpu':
        raise RuntimeError('Use CPU for the canonical warm starts')
    with (root / 'warm.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for objective in ('terminal', 'dense'):
            path = root / f'warm_{objective}.pt'
            report = out / f'warm_{objective}.json'
            if path.exists() and report.exists() and digest(path) == json.loads(report.read_text())['sha256']:
                continue
            rng = np.random.default_rng(args.actor)
            start = time.monotonic()
            costs = F.held_costs(directory, d['q'], objective == 'dense')
            states = labels = None
            sizes = []
            timings = []
            model = None
            for rnd in range(3):
                stamp = time.monotonic()
                sampled = (F.behavior_states(data, ids, rng) if rnd == 0 else
                           F.own_states(d, torch.as_tensor(ids), model, rng))
                if not np.isin(sampled[:, 0], ids).all():
                    raise ValueError('Unexpected development rows in training')
                current = torch.as_tensor(sampled)
                y = F.targets(costs, current)
                states = current if states is None else torch.cat((states, current))
                labels = y if labels is None else torch.cat((labels, y))
                fit_start = time.monotonic()
                model = F.fit(d, states, labels, args.actor, 30)
                sizes.append(len(states))
                timings.append(dict(sample_and_label=fit_start-stamp, fit=time.monotonic()-fit_start))
                print(meta, objective, rnd, len(states), timings[-1], flush=True)
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('Invalid pretraining model')
            F.atomic_save(model.cpu().state_dict(), path)
            info = dict(**meta, seconds=time.monotonic()-start, objective=objective, states=sizes,
                        updates=sum(30*math.ceil(n/1024) for n in sizes), scored_training_pools=30*sum(sizes),
                        scored_prefix_pools=2*sum(len(ix)*(int(d['q'][ix].max())-F.FIRST+1)
                            for ix in torch.as_tensor(ids).split(128)),
                        times=timings, sha256=digest(path), complete=True)
            write_json(report, info)
            print('finished', objective, info['seconds'])
            if return_terminal and objective == 'terminal':
                return model, states, labels


if __name__ == '__main__':
    warm(parse().parse_args())
