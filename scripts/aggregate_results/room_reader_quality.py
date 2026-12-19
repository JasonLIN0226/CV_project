"""Pair room outcomes before estimating target differences and reader interactions."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.aggregate_results.room_learned_comparison import DRAWS, ROOMS, SEEDS, TASKS


READERS = ('rgb', 'early', 'flip', 'platt')
STARTS = ('fresh', 'warm')
TARGETS = ('observed', 'imitation')
QUALITY = ('view_brier', 'view_accuracy', 'full_brier', 'full_success')
METRICS = ('success', 'brier', 'hit')


def summarize(x, metrics):
    if x.shape != (len(SEEDS), len(ROOMS), len(metrics)) or not np.isfinite(x).all():
        raise ValueError('Incomplete paired results')
    rooms = x.mean(0)
    limits = np.quantile(rooms[DRAWS].mean(1), [.025, .975], axis=0, method='inverted_cdf')
    return {m: dict(mean=float(rooms[:, i].mean()), ci95=limits[:, i].tolist(),
                    by_seed_room=x[:, :, i].tolist()) for i, m in enumerate(metrics)}


def interval(d, points=True):
    def fmt(value):
        return f'{value * 100:+.2f}' if points else f'{value:+.4f}'
    return f"{fmt(d['mean'])} [{fmt(d['ci95'][0])}, {fmt(d['ci95'][1])}]"


def read(directory, task, seed):
    stem = f'{task}-{seed}.json'
    data = json.loads((directory / stem).read_text())
    source = json.loads((directory.parent / 'room_exact_dp_20261212' / stem).read_text())
    if (data['task'], data['seed']) != (task, seed):
        raise ValueError(stem)
    if directory.name == 'room_reader_quality_matched_20261212':
        expected = sorted(range(1, 17), key=lambda i: f'FloorPlan{i}.npz')
        if data.get('training_order') != expected or not data.get('verified_prefix'):
            raise ValueError(f'{stem} did not recover the original 45-epoch reader')
        old = json.loads((directory.parent / 'room_reader_quality_20261212' / stem).read_text())
        for reader in ('rgb', 'platt'):
            if data['quality'][reader] != old['quality'][reader]:
                raise ValueError(f'{stem} unexpected change to {reader} readout')
            for start in STARTS:
                for target in TARGETS:
                    name = f'{reader}_{start}_{target}'
                    for readout in ('rgb', 'platt'):
                        if data['methods'][name][readout] != old['methods'][name][readout]:
                            raise ValueError(f'{stem} changed {name} paths or scores on {readout}')
    for key in ('checkpoint_sha256', 'task', 'seed', 'room', 'route', 'mask', 'site', 'reset', 'goals'):
        np.testing.assert_array_equal(data[key], source[key])
    rooms = np.array(data['room'])
    goals = np.asarray(data['goals'], float)
    np.testing.assert_array_equal(rooms, np.repeat(ROOMS, 144))
    if len(set(zip(rooms, data['route'], data['mask'], data['site']))) != 720:
        raise ValueError('Repeated request')
    if set(data['controls']) != {f'rgb_{s}_{t}' for s in STARTS for t in TARGETS}:
        raise ValueError('Missing replayed original reader')

    def score(row):
        p = np.asarray(row['p'])
        if p.shape != (720,) or not np.all((0 <= p) & (p <= 1)):
            raise ValueError('Invalid forecast')
        np.testing.assert_array_equal(row['success'], (p >= .5) == goals)
        return np.asarray(row['success']), (p - goals)**2

    quality, outcomes = {}, {}
    for reader in READERS:
        q = data['quality'][reader]
        p, y = np.array(q['view_p']), np.array(q['view_y'])
        if p.shape != (5, 48) or not np.all((0 <= p) & (p <= 1)):
            raise ValueError('Invalid designated-site views')
        np.testing.assert_array_equal(y, data['quality']['rgb']['view_y'])
        np.testing.assert_array_equal(y, goals.reshape(5, 6, 8, 3)[:, 0].repeat(2, axis=2).reshape(5, 48))
        success, brier = score(q['full'])
        quality[reader] = np.column_stack((((p - y)**2).mean(1), ((p >= .5) == y).mean(1),
                                           brier.reshape(5, -1).mean(1), success.reshape(5, -1).mean(1)))
        for start in STARTS:
            for target in TARGETS:
                name = f'{reader}_{start}_{target}'
                if len(data['curves'][name]) != 30 or not np.isfinite(data['curves'][name]).all():
                    raise ValueError(f'Incomplete fit {name}')
                row = data['methods'][name]
                for deploy in READERS:
                    success, brier = score(row[deploy])
                    series = np.column_stack((success, brier, row['hit']))
                    outcomes[start, reader, deploy, target] = series.reshape(5, 144, 3).mean(1)
    receipt = {k: data[k] for k in ('seed', 'job', 'checkpoint_sha256', 'controls', 'platt')}
    return quality, outcomes, receipt


def analyze(directory, task):
    quality, outcomes, receipts = zip(*(read(directory, task, seed) for seed in SEEDS))
    result = dict(sources=receipts, quality={}, starts={})
    for reader in READERS:
        q = np.stack([v[reader] for v in quality])
        diff = np.stack([v[reader] - v['rgb'] for v in quality])
        result['quality'][reader] = dict(scores=summarize(q, QUALITY), minus_rgb=summarize(diff, QUALITY))
    for start in STARTS:
        cells, gaps, contrasts = {}, {}, {}
        for train in READERS:
            cells[train] = {}
            for deploy in READERS:
                series = {t: np.stack([v[start, train, deploy, t] for v in outcomes]) for t in TARGETS}
                gap = series['observed'] - series['imitation']
                gaps[train, deploy] = gap
                cells[train][deploy] = dict(observed=summarize(series['observed'], METRICS),
                                            imitation=summarize(series['imitation'], METRICS),
                                            gap=summarize(gap, METRICS))
        for r in READERS[1:]:
            base = gaps['rgb', 'rgb']
            overall = gaps[r, r] - base
            training = gaps[r, 'rgb'] - base
            readout = gaps['rgb', r] - base
            contrasts[r] = dict(overall=summarize(overall, METRICS),
                                training=summarize(training, METRICS),
                                readout=summarize(readout, METRICS),
                                interaction=summarize(overall - training - readout, METRICS))
        result['starts'][start] = dict(cells=cells, contrasts=contrasts)
    return result


def markdown(tasks):
    lines = [
        '# Reader quality and the choice of supervision on AI2-THOR', '',
        'Both policies optimize terminal loss by exact DP. One target uses measured command outcomes. '
        'The other imitates the frozen reader’s full-prefix forecast. All selectors see the same original RGB features. '
        'Each alternative reader uses only a single image at a time, with no development-room calibration.', '',
        '[Protocol](protocol.md) · [All training and readout combinations, seeds and rooms](summary.json)', '',
        '## Reader quality', '',
        'View metrics use the 48 designated-site camera slots in each room. Full-prefix metrics use every '
        'available visit to the requested site. Brier scores are squared probability errors. Lower is better. '
        'The difference subtracts the original RGB reader.', '',
        '| Task | Reader | View Brier | Difference [95%] | View accuracy | Full Brier | Full success |',
        '|---|---|---:|---:|---:|---:|---:|']
    for task, title in TASKS.items():
        for reader, quality in tasks[task]['quality'].items():
            q = {k: v['mean'] for k, v in quality['scores'].items()}
            change = interval(quality['minus_rgb']['view_brier'], False) if reader != 'rgb' else '—'
            lines.append(f"| {title} | {reader} | {q['view_brier']:.4f} | {change} | {q['view_accuracy']:.2%} | "
                         f"{q['full_brier']:.4f} | {q['full_success']:.2%} |")
    for start, label in [('fresh', 'Shared random initialization'), ('warm', 'Shared supervised initialization')]:
        lines.extend(['', f'## {label}', '',
                      'Training and deployment use the same reader within each row. Gaps are observed minus imitation. '
                      'Positive success gaps in percentage points and negative Brier gaps favor observed outcomes.', '',
                      '| Task | Reader | Observed success | Imitation success | Gap [95%] | Observed Brier | Imitation Brier | Gap [95%] |',
                      '|---|---|---:|---:|---:|---:|---:|---:|'])
        for task, title in TASKS.items():
            panel = tasks[task]['starts'][start]
            for reader in READERS:
                cell = panel['cells'][reader][reader]
                obs, imit, gap = cell['observed'], cell['imitation'], cell['gap']
                lines.append(f"| {title} | {reader} | {obs['success']['mean']:.2%} | {imit['success']['mean']:.2%} | "
                             f"{interval(gap['success'])} | {obs['brier']['mean']:.4f} | {imit['brier']['mean']:.4f} | "
                             f"{interval(gap['brier'], False)} |")
        lines.extend(['', '### Change in success gap relative to original RGB', '',
                      'Training alone fixes the deployment reader. Readout alone fixes every retained path. '
                      'The interaction is the overall shift minus those two contributions. All values are percentage points.', '',
                      '| Task | Reader | Overall [95%] | Training alone [95%] | Readout alone [95%] | Interaction [95%] |',
                      '|---|---|---:|---:|---:|---:|'])
        for task, title in TASKS.items():
            for reader, contrast in tasks[task]['starts'][start]['contrasts'].items():
                cells = [interval(contrast[k]['success']) for k in ('overall', 'training', 'readout', 'interaction')]
                lines.append(f'| {title} | {reader} | ' + ' | '.join(cells) + ' |')
    lines.extend(['', 'Physical success uses 120 previously measured transitions. The 720 requests per task and seed '
                  'share five development kitchens. Intervals use all 3,125 paired bootstrap draws of those kitchens, '
                  'conditional on seeds 17, 29 and 43. They are exploratory and unadjusted for multiple comparisons. '
                  'Both supervised-start policies inherit outcome labels from their common checkpoint.'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tasks = {task: analyze(args.out, task) for task in TASKS}
    result = dict(job=os.getenv('SLURM_JOB_ID'), seeds=SEEDS, rooms=ROOMS.tolist(), tasks=tasks)
    report = markdown(tasks)
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (args.out / 'README.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
