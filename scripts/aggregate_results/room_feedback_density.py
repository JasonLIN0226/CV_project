"""Validate final selectors, then summarize paired D1 and D2 development outcomes."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.room_learned_comparison import METRICS, ROOMS, SEEDS, TASKS, difference
from scripts.train_scorer import room_feedback_density as F

LABEL = dict(terminal='Terminal / deployed', uniform='Uniform', event='Shuffle + restoration',
             mixed='Mixed, exact', k1='Mixed, 1 draw', k4='Mixed, 4 draws', k16='Mixed, 16 draws')
PAIRS = [('mixed', 'k1'), ('mixed', 'k4'), ('mixed', 'k16'), ('k4', 'k1'), ('k16', 'k1'),
         ('uniform', 'terminal'), ('event', 'terminal'), ('mixed', 'terminal')]


def check(args, task, seed):
    stem = f'{task}-{seed}'
    r = json.loads((args.out / f'{stem}.json').read_text())
    archived = (args.out.parent / 'room_exact_dp_20261212' / f'{stem}.json').read_bytes()
    source = json.loads(archived)
    checkpoint = args.save / f'{stem}.pt'
    if (r['seed'] != seed or r['task'] != task or r['source_sha256'] != hashlib.sha256(archived).hexdigest()
            or r['checkpoint_sha256'] != source['checkpoint_sha256']
            or r['saved_sha256'] != hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
        raise ValueError(f'Provenance mismatch for {stem}')
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    rooms, routes, masks, sites, goals = [np.asarray(r[k]) for k in ('room', 'route', 'mask', 'site', 'goals')]
    keys = set(itertools.product(ROOMS, range(6), range(8), range(3)))
    if len(rooms) != len(keys) or set(zip(rooms, routes, masks, sites)) != keys:
        raise ValueError('Unexpected development requests')
    for key in ('room', 'route', 'mask', 'site', 'goals', 'reset'):
        np.testing.assert_array_equal(r[key], source[key])
    for k, initial in F.D.selector(49, seed).state_dict().items():
        torch.testing.assert_close(data['initial'][k], initial, rtol=0., atol=0.)
    scores = {}
    for arm in F.ARMS:
        entry = r['results'][arm]
        np.testing.assert_array_equal(entry['target'], F.weights(arm).numpy())
        a = entry['greedy']
        p = np.asarray(a['p'])
        np.testing.assert_array_equal((p >= .5) == goals, a['success'])
        np.testing.assert_allclose((p - goals)**2, a['final'], atol=1e-6, rtol=0.)
        values = np.stack([a[k] for k in METRICS], axis=1)
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f'Invalid outcomes {stem}/{arm}')
        scores[arm] = np.stack([values[rooms == room].mean(0) for room in ROOMS])
        c = entry['compute']
        draws = int(arm[1:]) if arm.startswith('k') else int(np.count_nonzero(entry['target']))
        if (c['pools'] != 3801600 or c['updates'] != 360 or c['draws'] != draws*768*30
                or c['mac'] != r['results']['terminal']['compute']['mac'] or c['mac'] <= 0
                or c['queries'] != sum(c['distinct_by_clock']) or c['seconds'] <= 0
                or not 768*30 <= c['queries'] <= min(9, draws)*768*30
                or len(entry['curve']) != 30 or not np.isfinite(entry['curve']).all()
                or any(not v.isfinite().all() for v in data['fits'][arm].values())
                or data['paths'][arm].shape != (9, 720, 2)):
            raise ValueError(f'Missing fit or unmatched budget in {stem}/{arm}')
        if entry['stochastic']['0'] != r['results']['terminal']['stochastic']['0']:
            raise ValueError('Unequal starting policies')
    for epoch in ('0', '10', '30'):
        audit = r['noise'][epoch]['by_k']
        for q in F.SAMPLED:
            exact = audit[f'k{q}']['trace']
            if exact <= 0 or exact != audit['k1']['trace'] / q:
                raise ValueError('Invalid variance decomposition')
    return r, scores


def delta(x, scale=1., digits=5):
    v, (lo, hi) = x['mean'], x['ci95']
    return f'{v*scale:+.{digits}f} [{lo*scale:+.{digits}f}, {hi*scale:+.{digits}f}]'


def panel(args, task, lines):
    rows, scores = zip(*(check(args, task, seed) for seed in SEEDS))
    for key in ('room', 'route', 'mask', 'site', 'goals', 'reset'):
        for row in rows[1:]:
            np.testing.assert_array_equal(rows[0][key], row[key])
    arms = {a: np.stack([s[a] for s in scores]) for a in F.ARMS}
    out = dict(arms={}, paired={}, variance={}, jobs=[r['job'] for r in rows],
               controls=[r['controls'] for r in rows])
    lines.extend([f'## {TASKS[task]}', '',
                  '| Training | Success | Final Brier | Early Brier | Site kept | Queries per history | Fit seconds |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for arm, values in arms.items():
        scores = values.mean(axis=(0, 1))
        entries = [r['results'][arm] for r in rows]
        compute = [e['compute'] for e in entries]
        queries = np.mean([v['queries'] for v in compute]) / (768*30)
        seconds = np.mean([v['seconds'] for v in compute])
        out['arms'][arm] = dict(mean=dict(zip(METRICS, scores.tolist())), by_seed=values.mean(1).tolist(),
                                by_seed_room=values.tolist(), compute=compute)
        lines.append(f'| {LABEL[arm]} | {scores[0]:.2%} | {scores[1]:.5f} | {scores[2]:.5f} | '
                     f'{scores[3]:.2%} | {queries:.2f} | {seconds:.1f} |')
    lines.extend(['', '| First minus second | Success, points [95%] | Final Brier [95%] | Early Brier [95%] |',
                  '|---|---:|---:|---:|'])
    for a, b in PAIRS:
        paired = arms[a] - arms[b]
        diffs = difference(paired.mean(0))
        for i, metric in enumerate(METRICS):
            diffs[metric]['by_seed'] = paired[:, :, i].mean(1).tolist()
        out['paired'][a + '_minus_' + b] = diffs
        lines.append(f"| {LABEL[a]} − {LABEL[b]} | {delta(diffs['success'], 100, 2)} | "
                     f"{delta(diffs['final'])} | {delta(diffs['early'])} |")
    lines.extend(['', 'Expected mixed Brier under each stochastic selector at fixed training epochs, lower is better.',
                  '', '| Mixed target | ' + ' | '.join(map(str, F.CHECKPOINTS)) + ' |', '|---|' + '---:|'*8])
    for arm in ('k1', 'k4', 'k16', 'mixed'):
        curves = np.asarray([[r['results'][arm]['stochastic'][str(t)]['mixed']
                              for t in F.CHECKPOINTS] for r in rows])
        out['arms'][arm]['mixed_curve_by_seed'] = curves.tolist()
        lines.append(f"| {LABEL[arm]} | " + ' | '.join(f'{m:.5f}' for m in curves.mean(0)) + ' |')
    lines.extend(['', 'Gradient variance from sampling query times on a shared batch. '
                  'Each entry gives the exact trace and the empirical squared error from 32 replicates.',
                  '', '| Epoch | Squared full gradient | 1 draw | 4 draws | 16 draws | All |',
                  '|---|---:|---:|---:|---:|---:|'])
    for epoch in ('0', '10', '30'):
        audits = [r['noise'][epoch] for r in rows]
        norm = np.mean([x['norm_squared'] for x in audits])
        out['variance'][epoch] = audits
        cells = []
        for key in ('k1', 'k4', 'k16', 'mixed'):
            exact, sampled = [np.mean([x['by_k'][key][m] for x in audits]) for m in ('trace', 'empirical_mse')]
            cells.append(f'{exact:.3g} / {sampled:.3g}')
        lines.append(f"| {epoch} | {norm:.3g} | " + ' | '.join(cells) + ' |')
    max_diff = max(max(v.values()) for row in rows for v in row['controls'].values())
    lines.extend(['', f"Maximum discrepancy from archived terminal and mixed controls across all indicators "
                  f"and forecast scores was {max_diff:.3g}.", ''])
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    for option in ('out', 'save'):
        ap.add_argument('--' + option, required=True, type=Path)
    args = ap.parse_args()
    intro = ['# Comparing query weights and sampling density', '',
             'Three fixed seeds on five development kitchens per task. '
             'Higher greedy success and lower Brier loss are better. The primary density contrast is exact mixed '
             'feedback minus one sampled query. The reference for weighting is the terminal deployment query. '
             'Paired intervals resample five rooms, keeping seeds and requests together. '
             '[Prespecified analysis](../roadmap_20261212/feedback.md) · [Paired results and seeds](summary.json)', '']
    tables, records = [], {}
    for task in TASKS:
        records[task], rows = panel(args, task, tables)
    mac = rows[0]['results']['terminal']['compute']['mac']
    intro.extend([f'Every arm uses 360 updates and {mac:,} selector linear MACs per seed. '
                  f"Each frozen world model supplied {rows[0]['rgb_views']:,} RGB scores in {rows[0]['rgb_forwards']} batches "
                  f"for the two splits and a shared training table of {rows[0]['table_query_pairs']:,} "
                  'query and memory pairs. No additional world model or simulator calls occur during fitting. '
                  'Query counts are distinct clocks receiving nonzero weight per history per update. '
                  'Fit time excludes diagnostics and table construction.', ''])
    result = dict(metrics=METRICS, tasks=records, seeds=SEEDS, epochs=F.CHECKPOINTS,
                  rooms=ROOMS.tolist(), report_job=os.getenv('SLURM_JOB_ID'))
    (args.out / 'summary.json').write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
    (args.out / 'summary.md').write_text('\n'.join(intro + tables))
    print('\n'.join(tables))


if __name__ == '__main__':
    main()
