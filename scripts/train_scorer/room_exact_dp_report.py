"""Paired summaries for the household development replay."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


METHODS = {
    'coverage': 'Site coverage + confidence',
    'terminal': 'Original supervised, final',
    'dense': 'Original supervised, mixed',
    'own_terminal': 'One improvement, final',
    'own_dense': 'One improvement, mixed',
    'fresh_terminal': 'Direct DP, fresh, final',
    'fresh_dense': 'Direct DP, fresh, mixed',
    'warm_terminal': 'Direct DP, supervised start, final',
    'warm_dense': 'Direct DP, supervised start, mixed',
}
METRICS = ('early', 'final', 'mixed', 'success', 'change_success', 'hit')
CONTRASTS = [
    ('warm_dense', 'fresh_dense'), ('warm_terminal', 'fresh_terminal'),
    ('fresh_dense', 'fresh_terminal'), ('warm_dense', 'warm_terminal'),
    ('warm_dense', 'dense'), ('warm_terminal', 'terminal'),
    ('fresh_dense', 'own_dense'), ('fresh_terminal', 'own_terminal'),
    ('fresh_dense', 'coverage'), ('fresh_terminal', 'coverage'),
    ('warm_dense', 'coverage'), ('warm_terminal', 'coverage'),
]


def task_summary(out, task):
    rows = [json.loads((out / f'{task}-{seed}.json').read_text()) for seed in (17, 29, 43)]
    for seed, row in zip((17, 29, 43), rows):
        if (row['task'], row['seed']) != (task, seed) or set(row['methods']) != set(METHODS):
            raise ValueError('Mismatched result file')
        for key in ('room', 'site', 'goals', 'mask', 'route', 'reset'):
            np.testing.assert_array_equal(row[key], rows[0][key])
        if len(row['room']) != 720 or max(max(e.values()) for e in row['control_max_errors'].values()) > 1e-4:
            raise ValueError('Control mismatch')
    rooms = np.asarray(rows[0]['room'])
    change = np.asarray(rows[0]['reset']) != np.asarray(rows[0]['goals'])
    means = {}
    for name in METHODS:
        samples = {}
        for metric in METRICS:
            key = 'success' if metric == 'change_success' else metric
            values = np.asarray([r['methods'][name][key] for r in rows], dtype=float)
            by_room = []
            for room in range(21, 26):
                take = rooms == room
                if metric == 'change_success':
                    take &= change
                if take.sum() != (72 if metric == 'change_success' else 144):
                    raise ValueError(f'Unexpected room size {room}')
                by_room.append(values[:, take].mean())
            samples[metric] = np.array(by_room)
        means[name] = samples
    draws = np.array(list(itertools.product(range(5), repeat=5)))
    contrasts = {}
    for a, b in CONTRASTS:
        paired = {}
        for metric in METRICS:
            d = means[a][metric] - means[b][metric]
            interval = np.quantile(d[draws].mean(axis=1), [.025, .975], method='inverted_cdf')
            paired[metric] = dict(delta=float(d.mean()), ci95=interval.tolist(), room_deltas=d.tolist())
        contrasts[f'{a} - {b}'] = paired
    averages = {name: {k: float(v.mean()) for k, v in scores.items()} for name, scores in means.items()}
    return dict(means=averages, contrasts=contrasts, jobs=[r['job'] for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    out = ap.parse_args().out
    report = ['# Direct policy optimization on household replay', '',
              'These are exploratory results on five previously inspected AI2-THOR development kitchens. '
              'The raw RGB reader is frozen. Each command is scored by lookup in 120 existing physical transitions. '
              'No new simulator sessions were run for this comparison. [Protocol](protocol.md) · [All paired results](summary.json)', '',
              'Lower Brier is better. Success, success when a change was necessary, and coverage of the requested site are percentages. '
              'Mixed feedback averages the final Brier and mean earlier Brier equally. The direct DP arms optimize a stochastic policy and deploy greedily. '
              'Supervised starts incur extra pretraining.', '']
    results = {}
    for task, title in [('open', 'Cabinets and drawers'), ('switch', 'Switches and appliances')]:
        result = results[task] = task_summary(out, task)
        report.extend([f'## {title}', '',
                       '| Selector | Early Brier | Final Brier | Mixed | Success | Change needed | Site kept |',
                       '|---|---:|---:|---:|---:|---:|---:|'])
        for name, values in result['means'].items():
            cells = [f'{values[k]:.4f}' if k in METRICS[:3] else f'{values[k]:.1%}' for k in METRICS]
            report.append('| ' + ' | '.join([METHODS[name], *cells]) + ' |')
        report.extend(['', '| Paired difference | Final Brier [95%] | Success in points [95%] |',
                       '|---|---:|---:|'])
        for a, b in CONTRASTS:
            pair = result['contrasts'][f'{a} - {b}']
            cells = [f'{METHODS[a]} minus {METHODS[b]}']
            for metric, scale, places in [('final', 1, 4), ('success', 100, 1)]:
                d = pair[metric]
                delta, lo, hi = [f'{v*scale:+.{places}f}' for v in [d['delta'], *d['ci95']]]
                cells.append(f'{delta} [{lo}, {hi}]')
            report.append('| ' + ' | '.join(cells) + ' |')
        report.append('')
    report.append('Intervals use all 3,125 ordered bootstrap resamples of five rooms, retaining all three seeds and all episodes within each room. '
                  'Only the fresh-start comparison holds initialization identical across feedback schedules. '
                  'The supervised-start comparison also changes the prior training objective.')
    (out / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (out / 'README.md').write_text('\n'.join(report) + '\n')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
