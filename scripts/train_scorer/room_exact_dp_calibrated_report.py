"""Paired uncertainty for training-price and deployment-readout interventions."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


ARMS = {
    'fresh_dense': 'Fresh, mixed',
    'fresh_terminal': 'Fresh, final',
    'warm_dense': 'Supervised start, mixed',
    'warm_terminal': 'Supervised start, final',
}
CONTROLS = {'coverage': 'Coverage + confidence', 'terminal': 'Original final', 'dense': 'Original mixed'}
METRICS = ('early', 'final', 'mixed', 'success', 'hit')


def summarize(out, task):
    files = [json.loads((out / f'{task}-{s}.json').read_text()) for s in (17, 29, 43)]
    for seed, row in zip((17, 29, 43), files):
        if (row['task'], row['seed']) != (task, seed):
            raise ValueError('Mismatched input')
        if len(row['control_max_errors']) != 10 or max(max(x.values()) for x in row['control_max_errors'].values()) > 1e-4:
            raise ValueError('Control mismatch')
        for key in ('room', 'route', 'mask', 'site', 'goals', 'reset'):
            np.testing.assert_array_equal(row[key], files[0][key])
    rooms = np.asarray(files[0]['room'])
    np.testing.assert_array_equal(np.sort(rooms), np.repeat(np.arange(21, 26), 144))
    per_room = {}
    for name in files[0]['methods']:
        scores = np.asarray([[f['methods'][name][k] for k in METRICS] for f in files], dtype=float)
        per_room[name] = np.stack([scores[:, :, rooms == r].mean(axis=(0, 2)) for r in range(21, 26)])
    draws = np.array(list(itertools.product(range(5), repeat=5)))
    contrasts = {}
    for key in ARMS:
        for kind, a, b in [('prices', f'repriced_{key}_cal', f'{key}_cal'),
                           ('reader', f'{key}_cal', f'{key}_rgb'),
                           ('coverage', f'repriced_{key}_cal', 'coverage_cal'),
                           ('prices_rgb', f'repriced_{key}_rgb', f'{key}_rgb')]:
            d = per_room[a] - per_room[b]
            ci = np.quantile(d[draws].mean(axis=1), [.025, .975], axis=0, method='inverted_cdf')
            contrasts[f'{kind}_{key}'] = {
                k: dict(delta=float(d[:, i].mean()), ci95=ci[:, i].tolist(), rooms=d[:, i].tolist())
                for i, k in enumerate(METRICS)}
    means = {n: dict(zip(METRICS, v.mean(0).tolist())) for n, v in per_room.items()}
    return dict(means=means, contrasts=contrasts, jobs=[r['job'] for r in files])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    out = ap.parse_args().out
    report = ['# Reader calibration and direct policy optimization', '',
              '**Privileged calibration** uses a reference image from every pose in a known all-zero fixture state. '
              'Selector inputs remain the original RGB features throughout. Repricing changes only the reader that supplies the training losses. '
              'All controls reproduced the original archived pairs and scores within the protocol tolerance.', '',
              'This exploratory comparison replays physical outcomes recorded in five previously examined AI2-THOR development rooms. '
              'No new simulator sessions. [Protocol](protocol.md) · [All results](summary.json)', '']
    results = {}
    for task, title in [('open', 'Cabinets and drawers'), ('switch', 'Switches and appliances')]:
        result = results[task] = summarize(out, task)
        report.extend([f'## {title}', '',
                       '| Selector | Training prices | Readout | Early Brier | Final Brier | Mixed | Success | Site kept |',
                       '|---|---|---|---:|---:|---:|---:|---:|'])
        for arm, label in {**ARMS, **CONTROLS}.items():
            for prefix in (['', 'repriced_'] if arm in ARMS else ['']):
                for readout in ('rgb', 'cal'):
                    means = result['means'][prefix + arm + '_' + readout]
                    values = [f'{means[k]:.4f}' if k in METRICS[:3] else f'{means[k]:.1%}' for k in METRICS]
                    prices = 'Calibrated' if prefix else ('—' if arm == 'coverage' else 'RGB')
                    reader = 'Calibrated' if readout == 'cal' else 'RGB'
                    report.append('| ' + ' | '.join([label, prices, reader, *values]) + ' |')
        report.extend(['', '| DP arm | Intervention | Final Brier [95%] | Success in points [95%] | Site kept in points [95%] |',
                       '|---|---|---:|---:|---:|'])
        for arm, label in ARMS.items():
            for kind, explanation in [('prices', 'Calibrated minus RGB prices, calibrated readout'),
                                      ('reader', 'Calibrated minus RGB readout, RGB prices'),
                                      ('coverage', 'Repriced minus coverage, calibrated readout')]:
                pair = result['contrasts'][f'{kind}_{arm}']
                cells = [label, explanation]
                for metric, scale, places in [('final', 1, 4), ('success', 100, 1), ('hit', 100, 1)]:
                    d = pair[metric]
                    delta, lo, hi = [f'{v*scale:+.{places}f}' for v in [d['delta'], *d['ci95']]]
                    cells.append(f'{delta} [{lo}, {hi}]')
                report.append('| ' + ' | '.join(cells) + ' |')
        report.append('')
    report.append('Intervals use all 3,125 ordered room bootstrap samples with all seeds and episodes paired. '
                  'The primary contrast is the first row of each paired table. Lower Brier is better.')
    (out / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (out / 'README.md').write_text('\n'.join(report) + '\n')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
