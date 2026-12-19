"""Matched task outcomes for trained two-view household selectors."""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np


RUNS = Path(__file__).resolve().parents[2] / 'runs'
OUT = RUNS / 'room_learned_comparison_20261212'
SEEDS = (17, 29, 43)
TASKS = {'open': 'Cabinets and drawers', 'switch': 'Switches and appliances'}
NAMES = {'dp': 'Exact DP', 'imitation': 'Forecast imitation', 'reinforce': 'REINFORCE',
         'supervised': 'Earlier supervised selector'}
METRICS = ('success', 'final', 'early', 'hit')
ROOMS = np.arange(21, 26)
DRAWS = np.array(list(itertools.product(range(5), repeat=5)))


def read(task, seed, start):
    stem = f'{task}-{seed}.json'
    suffix = '_warm' if start == 'warm' else ''
    sources = [RUNS / 'room_exact_dp_20261212', RUNS / 'room_exact_dp_calibrated_20261212',
               OUT / ('imitation' + suffix), OUT / ('reinforce' + suffix), RUNS / 'room_feedback_20261211/calibrated_cost']
    raw, cal, imitation, rl, older = [json.loads((p / stem).read_text()) for p in sources]
    if (raw['task'], raw['seed']) != (task, seed):
        raise ValueError(stem)
    for row in (cal, imitation, rl, older):
        for key in ('room', 'site', 'goals', 'reset', 'task', 'seed'):
            np.testing.assert_array_equal(row[key], raw[key])
        if row is not older:
            for key in ('route', 'mask', 'checkpoint_sha256'):
                np.testing.assert_array_equal(row[key], raw[key])
    for row in (imitation, rl):
        if row.get('start', 'fresh') != start:
            raise ValueError('Unmatched starting checkpoint')
        if len(row['control_max_errors']) != 4:
            raise ValueError('Missing raw or calibrated control')
        for diff in row['control_max_errors'].values():
            if not (max(diff.values()) if isinstance(diff, dict) else diff) <= 1e-4:
                raise ValueError('DP replay failed')
    if not rl['gradient_max_error'] <= 1e-12:
        raise ValueError('Gradient check failed')
    for cost in rl['compute'].values():
        if not (cost['scored_pools'] == cost['dp_pools'] == 3801600 and cost['updates'] == 360):
            raise ValueError('Unmatched training budget')
    rooms = np.asarray(raw['room'])
    np.testing.assert_array_equal(np.sort(rooms), np.repeat(ROOMS, 144))
    keys = list(zip(rooms, raw['route'], raw['mask'], raw['site']))
    if len(set(keys)) != 720:
        raise ValueError('Repeated episode ID')
    result = {}
    for reader, prefix in [('rgb', ''), ('calibrated', 'cal_')]:
        for clock in ('dense', 'terminal'):
            dp = (raw['methods'][f'{start}_{clock}'] if not prefix else
                  cal['methods'][f'repriced_{start}_{clock}_cal'])
            old = older['methods'][clock + '_new'] if prefix else raw['methods'][clock]
            arms = {'dp': dp, 'imitation': imitation['methods'][prefix + 'imitation_' + clock],
                    'reinforce': rl['methods'][prefix + 'reinforce_' + clock], 'supervised': old}
            values = {}
            for name, series in arms.items():
                prob = np.asarray(series['p'])
                success = (prob >= .5) == raw['goals']
                if 'success' in series:
                    np.testing.assert_array_equal(success, series['success'])
                np.testing.assert_allclose((prob - raw['goals'])**2, series['final'], atol=1e-6)
                data = np.column_stack([success, series['final'], series['early'], series['hit']])
                if not np.isfinite(data).all():
                    raise ValueError('Invalid outcomes')
                values[name] = np.stack([data[rooms == r].mean(0) for r in ROOMS])
            result[f'{reader}_{clock}'] = values
    receipt = dict(seed=seed, reader=raw['checkpoint_sha256'], sampled=rl['compute'],
                   jobs=[s['job'] for s in (raw, cal, imitation, rl, older)])
    return result, receipt


def difference(d):
    ci = np.quantile(d[DRAWS].mean(1), [.025, .975], axis=0, method='inverted_cdf')
    return {m: dict(mean=float(d[:, i].mean()), ci95=ci[:, i].tolist(), by_room=d[:, i].tolist())
            for i, m in enumerate(METRICS)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', choices=('fresh', 'warm'), default='fresh')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        for task in TASKS:
            read(task, 17, args.start)
        print('Verified both tasks at seed 17')
        return
    warm = args.start == 'warm'
    dest = OUT / 'warm' if warm else OUT
    dest.mkdir(exist_ok=True)
    intro = ('The three continued training arms start from the same supervised RGB checkpoint for each task, seed and feedback schedule. '
             'All inherit outcome supervision. The earlier calibrated supervised reference was separately trained on calibrated costs.'
             if warm else 'The three matched methods start from the same random weights. The primary comparison uses a frozen RGB reader and mixed feedback.')
    protocol = '../protocol.md' if warm else 'protocol.md'
    lines = ['# Learned two-view selectors on AI2-THOR' + (' with a supervised start' if warm else ''), '',
             intro, '',
             'Each row pairs three seeds and five development kitchens. All selectors deploy greedily. '
             'A positive success difference favors our exact DP. Lower Brier is better. '
             f'[Protocol]({protocol}) · [Per-seed scores and room contrasts](summary.json)', '',
             'Exact DP, output imitation and REINFORCE share the same starting weights, 360 updates and '
             '3,801,600 candidate sets scored per fit. Imitation uses a full-prefix forecast for supervision. '
             'The earlier supervised selector has a different training schedule. All policies use the same '
             'recorded physical transitions. The calibrated reader additionally requires reference images.', '']
    results = dict(job=os.environ.get('SLURM_JOB_ID'), start=args.start, metrics=METRICS, seeds=SEEDS, rooms=ROOMS.tolist(),
                   sources={}, panels={})
    data = {}
    for task in TASKS:
        data[task], results['sources'][task] = zip(*(read(task, seed, args.start) for seed in SEEDS))
    for reader, label in [('rgb', 'Frozen RGB reader'), ('calibrated', 'Extra reference images')]:
        for clock, timing in [('dense', 'mixed feedback'), ('terminal', 'final query only')]:
            panel = f'{reader}_{clock}'
            results['panels'][panel] = {}
            lines.extend([f'## {label}, {timing}', '',
                          '| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |',
                          '|---|---|---:|---:|---:|---:|'])
            for task, title in TASKS.items():
                scores = {n: np.stack([s[panel][n] for s in data[task]]) for n in NAMES}
                summary = results['panels'][panel][task] = {}
                for name, pretty in NAMES.items():
                    mean = scores[name].mean((0, 1))
                    diff = difference((scores['dp'] - scores[name]).mean(0))
                    summary[name] = dict(mean=dict(zip(METRICS, mean.tolist())),
                                         seed_means=scores[name].mean(1).tolist(),
                                         by_seed_room=scores[name].tolist(), dp_minus=diff,
                                         supervised_minus=difference((scores['supervised'] - scores[name]).mean(0)))
                    d = diff['success']
                    lo, hi = d['ci95']
                    contrast = '—' if name == 'dp' else f"{100*d['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
                    lines.append(f'| {title} | {pretty} | {mean[0]:.2%} | {contrast} | {mean[1]:.4f} | {mean[3]:.1%} |')
            lines.append('')
    lines.append('Intervals use all 3,125 ordered paired resamples of five rooms and condition on the three fitted seeds. '
                 'These are exploratory, unadjusted estimates. No held-out confirmation rooms were evaluated.')
    (dest / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (dest / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
