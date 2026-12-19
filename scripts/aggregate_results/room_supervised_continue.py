"""Compare exact policy optimization with further supervised training on AI2-THOR."""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from .room_learned_comparison import METRICS, ROOMS, RUNS, SEEDS, TASKS, difference
else:
    from room_learned_comparison import METRICS, ROOMS, RUNS, SEEDS, TASKS, difference


OUT = RUNS / 'room_supervised_continue_20261212'
FEEDBACK = {'terminal': 'Final query only (primary)', 'dense': 'Mixed feedback (secondary)'}
ARMS = {'dp': 'Exact DP', 'continued': 'Matched CE', 'original_batch': 'Original-batch CE',
        'b0': 'B0'}
PAIRS = [('dp', 'continued'), ('dp', 'original_batch'), ('dp', 'b0'),
         ('continued', 'b0'), ('original_batch', 'b0')]
KEYS = set(itertools.product(ROOMS, range(6), range(8), range(3)))
POOLS = 3_801_600


def read(out, task, seed):
    path = out / f'{task}-{seed}.json'
    row = json.loads(path.read_text())
    if (row['task'], row['seed']) != (task, seed) or not row['checkpoint_sha256']:
        raise ValueError(f'{path} has incorrect provenance')
    rooms, routes, masks, sites, goals, reset = [
        np.asarray(row[k]) for k in ('room', 'route', 'mask', 'site', 'goals', 'reset')]
    if any(a.shape != (len(KEYS),) for a in (rooms, routes, masks, sites, goals, reset)):
        raise ValueError(f'{path} has an incomplete evaluation split')
    if set(zip(rooms, routes, masks, sites)) != KEYS or not np.isin(goals, [0, 1]).all():
        raise ValueError(f'{path} has incorrect episode IDs or goals')
    np.testing.assert_array_equal(reset, routes % 2)
    outcomes = {}
    for clock in FEEDBACK:
        replay = row['checks'][f'rebuild_{clock}']
        if (replay['max_difference'] != 0 or replay['records'] != 7 * 2304 * 9
                or max(row['checks'][f'b0_{clock}'].values()) > 1e-4):
            raise ValueError(f'{path} failed the B0 replay check for {clock}')
        budget = row['compute'][clock]
        mac = budget['dp']['mac']
        for name in ('dp', 'continued', 'original_batch'):
            b = budget[name]
            steps = (POOLS + 1023) // 1024 if name == 'original_batch' else 360
            if not (b['updates'] == steps and b['pools'] == POOLS and b['mac'] == mac > 0
                    and 0 < b['seconds'] < np.inf):
                raise ValueError(f'{path} invalid compute for {clock}/{name}: {b}')
        outcomes[clock] = {}
        for name in ARMS:
            series = row['methods'][f'{name}_{clock}']
            p = np.asarray(series['p'])
            data = np.column_stack([series[m] for m in METRICS])
            if (p.shape != goals.shape or data.shape != (len(KEYS), len(METRICS)) or
                    not ((0 <= p) & (p <= 1)).all() or not ((0 <= data) & (data <= 1)).all()):
                raise ValueError(f'{path} invalid outcomes for {clock}/{name}')
            np.testing.assert_array_equal((p >= .5) == goals, series['success'])
            np.testing.assert_allclose((p - goals)**2, series['final'], atol=1e-6)
            outcomes[clock][name] = np.stack([data[rooms == r].mean(0) for r in ROOMS])
    receipt = {k: row[k] for k in ('seed', 'job', 'checkpoint_sha256', 'checks', 'compute')}
    return outcomes, receipt, dict(zip(zip(rooms, routes, masks, sites), goals))


def interval(d, success=False):
    mean = d['mean']
    lo, hi = d['ci95']
    if success:
        return f'{100*mean:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]'
    return f'{mean:+.5f} [{lo:+.5f}, {hi:+.5f}]'


def panel(lines, data, clock):
    result = {}
    lines.extend([f'## {FEEDBACK[clock]}', '',
                  '| Task | Selector | Success | Final Brier | Early Brier | Requested site kept |',
                  '|---|---|---:|---:|---:|---:|'])
    contrasts = ['| Task | First minus second | Success, points [95%] | Final Brier [95%] | Early Brier [95%] |',
                 '|---|---|---:|---:|---:|']
    for task, title in TASKS.items():
        scores = {n: np.stack([s[clock][n] for s in data[task]]) for n in ARMS}
        arms, diffs = {}, {}
        for name, label in ARMS.items():
            x = scores[name]
            mean = x.mean((0, 1))
            arms[name] = dict(mean=dict(zip(METRICS, mean.tolist())),
                              seed_means=x.mean(1).tolist(), by_seed_room=x.tolist())
            lines.append(f'| {title} | {label} | {mean[0]:.2%} | {mean[1]:.5f} | '
                         f'{mean[2]:.5f} | {mean[3]:.2%} |')
        for a, b in PAIRS:
            delta = scores[a] - scores[b]
            d = difference(delta.mean(0))
            for i, m in enumerate(METRICS):
                d[m]['by_seed'] = delta[:, :, i].mean(1).tolist()
            diffs[f'{a}_minus_{b}'] = d
            contrasts.append(f"| {title} | {ARMS[a]} − {ARMS[b]} | {interval(d['success'], True)} | "
                             f"{interval(d['final'])} | {interval(d['early'])} |")
        result[task] = dict(methods=arms, contrasts=diffs)
    lines.extend(['', *contrasts, ''])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--check', action='store_true', help='Validate seed 17 only, without writing results')
    args = parser.parse_args()
    data, sources = {}, {}
    for task in TASKS:
        seeds = SEEDS[:1] if args.check else SEEDS
        data[task], sources[task], goals = zip(*(read(args.out, task, seed) for seed in seeds))
        if any(g != goals[0] for g in goals):
            raise ValueError(f'Mismatched evaluation targets across seeds for {task}')
    if args.check:
        print('Verified both tasks at seed 17')
        return
    tables = []
    panels = {clock: panel(tables, data, clock) for clock in FEEDBACK}
    lines = ['# Does exact DP beat continued supervision on AI2-THOR?', '',
             'The primary comparison is **Exact DP minus Matched CE on final-query success**. '
             'Positive success differences favor the first method. Lower Brier scores are better.', '',
             '| Task | DP − matched CE, points [95%] | DP − B0 [95%] | Matched CE − B0 [95%] |',
             '|---|---:|---:|---:|']
    for task, title in TASKS.items():
        d = panels['terminal'][task]['contrasts']
        contrasts = ('dp_minus_continued', 'dp_minus_b0', 'continued_minus_b0')
        lines.append(f'| {title} | ' + ' | '.join(interval(d[k]['success'], True) for k in contrasts) + ' |')
    lines.extend(['', 'All three continuations start at the same supervised selector (B0) within each task, '
                  'seed and feedback schedule. Each uses fresh AdamW state, the frozen RGB reader and greedy '
                  'deployment on the same recorded transitions. Exact DP differentiates expected prediction '
                  'loss through the selector’s own future decisions. Both cross-entropy (CE) controls reuse '
                  'the final B0 training set with fixed-survivor soft labels. This comparison jointly changes '
                  'the training target and the memory states receiving weight.', '',
                  'Intervals use all 3,125 ordered paired resamples of five development kitchens after averaging '
                  'the three seed-matched differences within each room. They condition on these seeds and are '
                  'unadjusted across comparisons. [Protocol](protocol.md) · [Room and seed results](summary.json)',
                  '', *tables])
    lines.extend(['## Training budget after B0', '',
                  'Exact DP and matched CE both use batches of 10,560 candidate pools and gradient clipping '
                  'at norm 1. Original-batch CE uses up to 1,024 pools per update without clipping. '
                  'Each fit scores the same number of pools with the same selector multiply–accumulate '
                  'count (MACs). Extra operations and elapsed times can differ.', '',
                  '| Continuation | Updates | Pools per fit | Selector MACs per fit | Mean seconds per fit |',
                  '|---|---:|---:|---:|---:|'])
    for name in ('dp', 'continued', 'original_batch'):
        costs = [r['compute'][clock][name] for rows in sources.values() for r in rows for clock in FEEDBACK]
        updates = sorted({c['updates'] for c in costs})
        macs = sorted({c['mac'] for c in costs})
        elapsed = np.mean([c['seconds'] for c in costs])
        lines.append(f"| {ARMS[name]} | {', '.join(map(str, updates))} | {POOLS:,} | "
                     f"{', '.join(format(m, ',') for m in macs)} | {elapsed:.2f} |")
    replays = [r['checks'][f'dp_{clock}'] for rows in sources.values() for r in rows for clock in FEEDBACK]
    changed = sum(x['success'] > 0 for x in replays)
    lines.extend(['', 'All reconstructed B0 weights matched the archived checkpoints exactly. '
                  f'{changed} of {len(replays)} repeated DP fits changed at least one greedy success outcome '
                  'relative to the earlier DP run. All contrasts use the new paired fits.'])
    result = dict(job=os.getenv('SLURM_JOB_ID'), metrics=METRICS, seeds=SEEDS, rooms=ROOMS.tolist(),
                  sources=sources, panels=panels)
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (args.out / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
