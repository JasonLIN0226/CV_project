"""One exact policy improvement on every clock of one released-policy path per episode."""
import argparse
import fcntl
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F


ARMS = ('terminal', 'dense')
EPOCHS = 30


def all_states(d, rows, model, generator):
    batches = []
    for batch in rows.split(128):
        pools, _ = F.trace(d, batch, model, generator)
        clocks = torch.arange(F.FIRST, F.FIRST + pools.shape[1], device=batch.device)
        episode, step = torch.where(clocks[None, :] <= d['q'][batch, None])
        batches.append(torch.cat((batch[episode, None], clocks[step, None], pools[episode, step]), 1))
    return torch.cat(batches)


def check_coverage(d, rows, states):
    lengths = d['q'][rows].long() - F.FIRST + 1
    if (lengths <= 0).any():
        raise ValueError('Training episode without a decision')
    starts = lengths.cumsum(0) - lengths
    clocks = torch.arange(len(states), device=rows.device) + F.FIRST
    if (not torch.equal(states[:, 0], rows.repeat_interleave(lengths))
            or not torch.equal(states[:, 1], clocks - starts.repeat_interleave(lengths))
            or not torch.equal(states[:, 4], states[:, 1] - F.P.R)):
        raise ValueError('Expected exactly one state per episode and eligible clock')


def write_receipt(path, receipt):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(receipt, indent=2) + '\n')
    tmp.replace(path)


def improve(args, root):
    path = root / 'one_step.json'
    previous = json.loads(path.read_text()) if path.exists() else {}
    done = {arm for arm in ARMS if arm in previous.get('jobs', {})
            and (root / f'one_{arm}.pt').is_file()}
    if previous.get('complete') and done == set(ARMS):
        print('Reusing both all-clock improvement fits', flush=True)
        return

    directory, data, d, _, _, archive = F.get_data(args)
    device = d['p'].device
    rows = torch.as_tensor(np.flatnonzero(data['split'] == 'train'), device=device)
    job = dict(id=os.environ.get('SLURM_JOB_ID'), host=platform.node(),
               device=str(device), torch=str(torch.__version__), cpus=torch.get_num_threads())
    cache = root / 'one_step_inputs.pt'
    if cache.exists():
        saved = torch.load(cache, map_location=device, weights_only=True)
        states, labels, source = saved['states'], saved['labels'], saved['job']
    else:
        model = F.R.Scorer().to(device).eval()
        w = torch.load(archive / 'scorers' / f'seed_{args.seed}.pt',
                       map_location=device, weights_only=False)
        model.load_state_dict(w.get('scorer', w))
        generator = torch.Generator(device=device).manual_seed(args.seed)
        states = all_states(d, rows, model, generator)
        labels = F.stochastic_labels(directory, d, rows, model, states)
        source = job
        done.clear()
    check_coverage(d, rows, states)
    if labels.shape != (len(states), 3, 2) or not torch.isfinite(labels).all():
        raise ValueError('Invalid one-step targets')
    if not cache.exists():
        F.atomic_save(dict(states=states.cpu(), labels=labels.cpu(), job=source), cache)

    counts = torch.bincount(states[:, 1]).tolist()
    receipt = dict(version=args.version, seed=args.seed, epochs=EPOCHS,
                   scope='Single improvement under the fixed released stochastic selector. '
                         'One shared sampled path per train episode, every eligible clock, '
                         'exact expectation over all subsequent drops for each action.',
                   train_episodes=len(rows), decisions=len(states),
                   counts_by_clock={t: counts[t] for t in range(F.FIRST, len(counts))},
                   jobs={'targets': source, **{arm: previous['jobs'][arm] for arm in done}},
                   complete=done == set(ARMS))
    write_receipt(path, receipt)
    print('Shared decisions', len(states), 'episodes', len(rows), flush=True)
    for column, arm in enumerate(ARMS):
        if arm in done:
            continue
        fitted = F.fit(d, states, labels[:, :, column], args.seed, EPOCHS)
        F.atomic_save(fitted.cpu().state_dict(), root / f'one_{arm}.pt')
        done.add(arm)
        receipt['jobs'][arm] = job
        receipt['complete'] = done == set(ARMS)
        write_receipt(path, receipt)
        print('Completed all-clock improvement', args.version, args.seed, arm, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'work', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--version', required=True, choices=F.VERSIONS)
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    root = args.work / args.version / f'seed_{args.seed}' / 'exact_all_clocks'
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'one_step.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        improve(args, root)


if __name__ == '__main__':
    main()
