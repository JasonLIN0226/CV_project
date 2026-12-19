"""Audit B2a and B2b repeats of the four previously reported PushT comparisons."""
import argparse
import itertools
import json
import os
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import optimization_pusht_crossover as X
else:
    import optimization_pusht_crossover as X

C = X.C


def audit(args, variant, objective, draws):
    earlier = SimpleNamespace(out=args.out.parent / 'optimization_continue_20261212',
                              base_out=args.out.parent / 'optimization_pusht_20261212', exception='omit')
    records, deltas = [], []
    for world, actor in itertools.product(C.READERS['interim'], C.SEEDS):
        if (variant, world, actor) == X.EXCEPTION and objective == 'terminal':
            continue
        old, first = C.read(earlier, variant, objective, world, actor)
        now, info = X.read_pair(args, variant, world, actor)
        now = now[objective, objective]
        info = info[objective]
        if (first['B0']['sha256'] != info['teacher'] or first['reader_sha256'] != info['world_model']
                or first['B0_more']['sha256'] != info[objective]['CE']['sha256']):
            raise ValueError('Different frozen world model, B0 or continued CE checkpoint')
        for prev, cur in [('B0', 'B0'), ('B0_more', 'CE')]:
            np.testing.assert_array_equal(old[prev], now[cur])
        key = f'{variant}/reader_{world}/actor_{actor}'
        a = json.loads((earlier.base_out / key / f'B3_{objective}.json').read_text())
        b = json.loads((args.out / key / f'from_{objective}/B3_{objective}.json').read_text())
        if (a['gpu'], b['gpu']) != ('NVIDIA L40S', 'NVIDIA H200') or any(
                a[k] != b[k] for k in ('torch', 'cuda', 'metadata', 'updates', 'ids', 'family')):
            raise ValueError('Incompatible original or crossover runs')
        if any(e['tau'] != 1. for e in a['history']):
            raise ValueError('Different DP temperature')
        start_diff = np.max(np.abs(np.asarray(a['history'][0]['episodes'])[:, -1]
                                   - np.asarray(b['history'][0]['episodes'])[:, -1]))
        drift = max(first['B3']['max_final_diff'], info[objective]['DP']['max_final_drift'])
        vals = dict(earlier=old['B0_more'] - old['B3'], repeat=now['CE'] - now['DP'],
                    change=old['B3'] - now['DP'])
        deltas.append(vals)
        records.append(dict(world_model=world, selector=actor, earlier_job=a['job'], repeat_job=b['job'],
                            world_model_sha256=info['world_model'], start_sha256=info['teacher'],
                            ce_sha256=info[objective]['CE']['sha256'], initial_greedy_max=float(start_diff),
                            score_drift=float(drift), earlier=float(vals['earlier'][:, 0].mean()),
                            repeat=float(vals['repeat'][:, 0].mean())))
    estimates = {k: C.estimate(np.stack([d[k] for d in deltas]).reshape(len(deltas), 32, 3, -1).mean(2),
                               draws) for k in ('earlier', 'repeat', 'change')}
    return dict(records=records, **estimates)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=X.Path, default=X.RUNS / 'optimization_crossover_20261212')
    args = p.parse_args()
    draws = np.random.default_rng(X.DRAW_SEED).integers(0, 32, (X.DRAWS, 32))
    data = dict(job=os.getenv('SLURM_JOB_ID'), panels={})
    lines = ['# PushT · Repeatability of the original comparisons', '',
             'This diagnostic compares the earlier L40S fits with new H200 fits on exactly the same '
             'previously reported seed pairs. Both use CPU scores. Each comparison holds the archived '
             'supervised weights, continued CE checkpoint, frozen world model, seeds, episodes, '
             'software versions, DP schedule and evaluation fixed. The GPU and training execution '
             'changed together. Any difference measures run sensitivity. Its cause remains open.', '',
             'Positive CE − DP favors DP on greedy final MSE. Change is the repeat gain minus the '
             'earlier gain. Intervals use the same 20,000 paired draws of 32 development families as B2b '
             'and condition on these fits. They do not describe training variability across reruns.', '',
             '| Rendering | Start and feedback | Pairs | Earlier CE − DP [95%] | Repeat CE − DP [95%] | Change [95%] |',
             '|---|---|---:|---:|---:|---:|']
    rows = []
    for v, o in itertools.product(C.VARIANTS, X.SCHEDULE):
        panel = data['panels'][v + '_' + o] = audit(args, v, o, draws)
        values = [C.interval(panel[k]['final']) for k in ('earlier', 'repeat', 'change')]
        lines.append(f"| {C.VARIANTS[v]} | {X.SCHEDULE[o]} | {len(panel['records'])} | " +
                     ' | '.join(values) + ' |')
        for r in panel['records']:
            rows.append(f"| {C.VARIANTS[v]} | {X.SCHEDULE[o]} | {r['world_model']} | {r['selector']} | "
                        f"{r['earlier']:+.5f} | {r['repeat']:+.5f} |")
    records = [r for x in data['panels'].values() for r in x['records']]
    lines.extend(['', 'These are the original two-world-model comparisons. The earlier final-only distractor '
                  'analysis omitted world model 29 with selector 17. The original mixed study used all six pairs. '
                  'The primary B2b grid omits this seed pair throughout the distractor analysis.', '',
                  f"Maximum initial greedy difference between runs was {max(r['initial_greedy_max'] for r in records):.6g}. "
                  f"Maximum per-episode final MSE drift on CPU rescoring was {max(r['score_drift'] for r in records):.6g}.",
                  '', '| Rendering | Start and feedback | World model | Selector | Earlier | Repeat |',
                  '|---|---|---:|---:|---:|---:|', *rows, '', '[Paired receipts and intervals](repeatability.json)'])
    (args.out / 'repeatability.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    (args.out / 'repeatability.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
