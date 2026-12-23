"""Post-hoc crossed timing control. The archived selector runs once per episode."""
import os
import sys
from pathlib import Path

import torch

from scripts.train_scorer import query_shift_common as C
from scripts.train_scorer.query_shift_world import fit
from scripts.evaluate.query_shift_controls import collapse, FIRST, X, A


@torch.inference_mode()
def retained(args, version, seed, d):
    archive = C.read(C.archive_root(args)/C.CLOCKS/version/f'crossover_{seed}.json')
    file = args.work/C.CLOCKS/version/f'reader_{seed}'/'terminal_mixed_DP.pt'
    digest = A.sha(file)
    if digest != archive['fit']['arms']['terminal_mixed_DP']['sha256']:
        raise ValueError('Archived selector has changed')
    policy = A.F.R.Scorer()
    policy.load_state_dict(A.load(file, 'cpu'))
    pools, last = X.W.rollout(d, torch.arange(len(d['q'])), policy.eval().requires_grad_(False))
    return torch.cat((pools[:, 1:, :2], last[:, None]), 1), digest


@torch.inference_mode()
def evaluate(d, y, basis, base, adapter, pairs):
    q = d['q']
    r, ix = torch.where(torch.arange(FIRST, int(q.max())+1)[None] <= q[:, None])
    t, idx = ix+FIRST, pairs[r, ix]
    if not ((idx[:, 0] >= 0) & (idx[:, 0] < idx[:, 1]) & (idx[:, 1] <= t-A.R)).all():
        raise ValueError('Illegal retained pair')
    ctx = A.context(d, r, t)
    recent = base(ctx)
    result = {}
    for method, (slots, mask) in [('archived_DP', (idx, torch.ones_like(idx, dtype=torch.bool))),
                                 ('full', A.slot_indices(t, 'full'))]:
        pred = recent + adapter(ctx, A.slots(d, r, t, slots, mask), mask)
        grid = torch.zeros(len(q), int(q.max())-FIRST+1, 2)
        grid[r, ix] = A.mse(pred, y['y'][r, t], y['squared'][r, t], basis)
        result[method] = collapse(q, grid)
    return result


def run(args):
    sys.addaudithook(A.block_private)
    version, seed = C.TASKS[args.task]
    if args.condition != 'balanced':
        raise ValueError('Use the original, fixed output projection')
    train = C.inputs(args, 'train', 'cpu')
    d, y, basis = C.inputs(args, 'validation', 'cpu')
    pairs, selector = retained(args, version, seed, d)
    record = dict(version=version, seed=seed, selector=selector, q=d['q'].tolist(),
                  job=os.environ['SLURM_JOB_ID'], cells={}, source=A.sha(Path(__file__)))
    for recent in ('replica', 'balanced'):
        args.condition = recent
        folder, out = C.paths(args)
        weights = C.weights(args, 'cpu')
        base = C.frozen(weights, 'recent', 'cpu')
        control = C.read(out/'controls.json')
        if (control['meta']['archived_selector'] != selector or control['meta']['q'] != record['q']
                or control['meta']['groups'] != record.setdefault('groups', control['meta']['groups'])):
            raise ValueError('Different episode order or selector')
        for history in ('replica', 'balanced'):
            entry = dict(recent_source=control['world'])
            if history == recent:
                adapter = C.frozen(weights, 'full', 'cpu')
            else:
                adapter, info = fit(*train, seed, history, 'full', base)
                if info['predictions'] != 172800 or info['updates'] != 2700:
                    raise ValueError('Unmatched training budget')
                file = folder / f'history_{history}.pt'
                A.F.atomic_save(adapter.state_dict(), file)
                entry.update(training=info, adapter=A.sha(file))
            scores = evaluate(d, y, basis, base, adapter, pairs)
            if history == recent:
                for k, arm in scores.items():
                    for metric in ('early', 'terminal'):
                        torch.testing.assert_close(torch.tensor(arm[metric]),
                            torch.tensor(control['methods'][k][metric]), rtol=1e-5, atol=6e-5)
                print('Replayed', recent, 'for both policies', flush=True)
            entry['scores'] = scores
            record['cells'][recent+'_'+history] = entry
    dest = args.out/'stages'
    dest.mkdir(exist_ok=True)
    C.write_json(dest/f'{version}-{seed}.json', record)
    print('Verified crossed schedules', version, seed)


if __name__ == '__main__':
    run(C.parser().parse_args())
