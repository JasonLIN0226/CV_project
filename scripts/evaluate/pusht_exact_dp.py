"""Greedy deployment and exact stochastic validation for the PushT all-clock fits."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F
from scripts.train_scorer.pusht_exact_dp import risk


def load_costs(directory, d, rows):
    costs = {}
    for t in range(F.FIRST, int(d['q'][rows].max()) + 1):
        table = torch.load(directory / 'costs' / f'{t}.pt', map_location='cpu', weights_only=True)
        n = t - F.P.R + 1
        if table.shape != (len(d['q']), n * (n - 1) // 2, len(F.P.HORIZONS)):
            raise ValueError(f'Invalid pair table shape at clock {t}')
        costs[t] = table.float().mean(-1).to(rows.device)
    return costs


def greedy_metrics(model, data, d, rows, reader, bases, costs):
    _, path = F.trace(d, rows, model)
    val = rows.cpu().numpy()
    q = data['q'][val]
    families = data['family'][val]
    current = torch.from_numpy(data['val_current'])
    truth = data['val_future']
    preds = np.empty_like(truth)
    errors = np.zeros((len(rows), path.shape[1], len(F.P.HORIZONS)), dtype=np.float64)
    max_error = 0.
    for t, table in costs.items():
        local = np.flatnonzero(q >= t)
        rr = rows[local]
        clocks = torch.full_like(rr, t)
        memory = path[local, t - F.FIRST]
        present, slots, future = F.reader_input(d, rr, clocks, memory)
        coeff = reader(present, slots, torch.ones_like(memory, dtype=slots.dtype), future)
        err = F.mse(d, rr, clocks, coeff, int(data['dim']))
        cached = table[rr, F.pair_id(*memory.T)]
        delta = (cached - err.mean(-1)).abs().max().item()
        if not np.isfinite(delta) or delta > 5e-5:
            raise ValueError(f'Pair table disagrees with reader at clock {t} by {delta}')
        max_error = max(max_error, delta)
        errors[local, t - F.FIRST] = err.cpu().numpy()
        end = q[local] == t
        if end.any():
            ix = local[end]
            preds[ix] = F.P.decode(coeff.cpu()[end], current[ix], bases).numpy()

    indices = np.arange(len(rows))
    last = q - F.FIRST
    final = errors[indices, last]
    early = (errors.sum(1) - final) / np.maximum(last[:, None], 1)
    decoded = ((preds - truth) ** 2).mean(-1)
    mismatch = float(np.max(np.abs(decoded - final)))
    if not np.isfinite(mismatch) or mismatch > 5e-5:
        raise ValueError(f'Decoded terminal forecast disagrees with projected error by {mismatch}')
    identified = np.zeros_like(final, dtype=bool)
    for family in np.unique(families):
        group = np.flatnonzero(families == family)
        if len(group) != 3:
            raise ValueError(f'Expected three siblings for {family}')
        distance = ((preds[group, None] - truth[None, group]) ** 2).mean(-1)
        identified[group] = distance.argmin(1) == np.arange(len(group))[:, None]
    kept = path.cpu().numpy()[indices, last]
    hits = data['marker'][val[:, None], kept].sum(1)
    return dict(final=final.tolist(), early=early.tolist(), kept=kept.tolist(),
                markers_kept=hits.tolist(), sibling_correct=identified.tolist(),
                per_clock=[episode[:n + 1].tolist() for episode, n in zip(errors, last)],
                max_pair_mse_difference=max_error, max_decode_mse_difference=mismatch,
                decisions_checked=int((last + 1).sum()))


def soft_metrics(model, d, rows, costs):
    def expected(dense):
        values = torch.cat([risk(model, d, costs, batch, dense=dense) for batch in rows.split(16)])
        if values.shape != rows.shape or not torch.isfinite(values).all():
            raise ValueError('Invalid exact validation risks')
        return values

    terminal = expected(False)
    dense = expected(True)
    early = torch.where(d['q'][rows] > F.FIRST, 2 * dense - terminal, 0.)
    return dict(soft_final=terminal.tolist(), soft_early=early.tolist(), soft_dense=dense.tolist())


@torch.inference_mode()
def evaluate(args):
    directory, data, d, reader, bases, archive = F.get_data(args)
    root = directory / 'exact_all_clocks'
    names = [f'{args.group}_{arm}' for arm in ('terminal', 'dense')]
    if args.group == 'one':
        training = json.loads((root / 'one_step.json').read_text())
        receipts = [training]
    else:
        training = {name: json.loads((root / f'{name}.json').read_text()) for name in names}
        receipts = list(training.values())
    digest = hashlib.sha256((archive / 'predictors' / f'seed_{args.seed}.pt').read_bytes()).hexdigest()
    if digest != str(data['predictor_sha256'].item()):
        raise ValueError('Predictor checkpoint changed since the inputs were prepared')
    for receipt in receipts:
        if (not receipt['complete'] or receipt['seed'] != args.seed or receipt['version'] != args.version
                or receipt.get('predictor_sha256', digest) != digest):
            raise ValueError('Incomplete or mismatched training receipt')
    val = np.flatnonzero(data['split'] == 'validation')
    rows = torch.as_tensor(val, device=d['p'].device)
    costs = load_costs(directory, d, rows)
    methods = {}
    for name in names:
        model = F.R.Scorer().to(rows.device).eval()
        model.load_state_dict(torch.load(root / f'{name}.pt', map_location=rows.device, weights_only=True))
        result = greedy_metrics(model, data, d, rows, reader, bases, costs)
        result.update(soft_metrics(model, d, rows, costs))
        methods[name] = result
        print(args.version, args.seed, name, 'greedy', np.mean(result['final']),
              'soft', np.mean(result['soft_final']), flush=True)

    job = dict(id=os.environ.get('SLURM_JOB_ID'), host=platform.node(),
               device=str(rows.device), torch=str(torch.__version__), cpus=torch.get_num_threads())
    report = dict(ids=data['id'][val].tolist(), family=data['family'][val].tolist(),
                  clocks=data['q'][val].tolist(), predictor_sha256=digest, seed=args.seed,
                  version=args.version, group=args.group, slurm=job['id'], job=job,
                  validation_episodes=len(val), horizons=F.P.HORIZONS, first_clock=F.FIRST,
                  training=training, methods=methods)
    out = args.out / args.version / f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f'.{args.group}.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(report, allow_nan=False) + '\n')
    tmp.replace(out / f'{args.group}.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'work', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--version', required=True, choices=F.VERSIONS)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--group', choices=('one', 'dp'), default='dp')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
