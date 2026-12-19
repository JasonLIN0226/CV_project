"""Paired credit-estimation checks and outcomes on five fixed development kitchens."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.room_learned_comparison import DRAWS, ROOMS, SEEDS, TASKS
from scripts.train_scorer import room_credit_estimators as G

ARMS = ('B0',) + G.ARMS
LABEL = dict(B0='Original B0', exact='Exact', sampled='4 rollouts', critic='Critic', energy='Critic + KL',
             exact_kl='Exact + KL', exact_long='Exact, 720 updates', sampled_long='4 rollouts, 720 updates')
PAIRS = [('energy', 'critic'), ('energy', 'exact_kl'), ('exact_kl', 'exact'),
         ('sampled', 'exact'), ('critic', 'sampled'), ('energy', 'exact_long'),
         ('energy', 'sampled_long'), ('critic', 'exact_long'), ('critic', 'sampled_long')]
PAIRS.extend((a, 'B0') for a in G.ARMS)
OUTCOMES = ('success', 'final', 'stochastic_mixed', 'stochastic_final', 'survival', 'hit')


def summarize(x):
    if x.shape != (3, 5) or not np.isfinite(x).all():
        raise ValueError('Missing paired rooms')
    rooms = x.mean(0)
    ci = np.quantile(rooms[DRAWS].mean(1), [.025, .975], method='inverted_cdf')
    return dict(mean=x.mean().item(), ci95=ci.tolist(), by_room=rooms.tolist(),
                by_seed=x.mean(1).tolist(), by_seed_room=x.tolist())


def fmt(s, percent=False):
    scale, n = (100, 2) if percent else (1, 5)
    lo, hi = s['ci95']
    return f"{scale*s['mean']:+.{n}f} [{scale*lo:+.{n}f}, {scale*hi:+.{n}f}]"


def read(args, task, seed):
    stem = f'{task}-{seed}'
    row = json.loads((args.out / f'{stem}.json').read_text())
    baseline = json.loads((args.out.parent / 'room_exact_dp_20261212' / f'{stem}.json').read_text())
    file = args.save / f'{stem}.pt'
    if (row['seed'] != seed or row['task'] != task or row['source_sha256'] != baseline['checkpoint_sha256']
            or row['saved_sha256'] != hashlib.sha256(file.read_bytes()).hexdigest()
            or row['rollouts'] != 4 or row['tau'] != .02):
        raise ValueError(f'Bad provenance {stem}')
    checkpoint = torch.load(file, weights_only=True, map_location='cpu')
    for key in ('room', 'route', 'mask', 'site', 'goals', 'reset'):
        np.testing.assert_array_equal(row[key], baseline[key])
    rooms = np.asarray(row['room'])
    if len(rooms) != 720 or set(zip(rooms, row['route'], row['mask'], row['site'])) != set(
            itertools.product(ROOMS, range(6), range(8), range(3))):
        raise ValueError('Invalid development grid')
    q = checkpoint['truth']
    estimates = {}
    for name, field in [('exact', 'truth'), ('sampled', 'sampled'), ('critic', 'estimated')]:
        estimated = checkpoint[field]
        if tuple(estimated.shape) != (240, 9, 3):
            raise ValueError('Unexpected price shape')
        calculated = G.errors(estimated, q)
        for key, vec in calculated.items():
            np.testing.assert_array_equal(vec.numpy(), row['estimates'][name][key])
        measures = []
        for room in ROOMS:
            ix = rooms[::3] == room
            gaps, valid, correct = [calculated[k].numpy()[ix] for k in ('relative_mae', 'valid', 'correct')]
            if valid.sum() == 0:
                raise ValueError('No ranked choices')
            measures.append([gaps.mean(), correct.sum()/valid.sum(), valid.mean()/27.])
        estimates[name] = np.asarray(measures)
    mac = row['critic_compute']['mac']
    if row['critic_compute']['updates'] != 360 or row['critic_compute']['pools'] != 207360:
        raise ValueError('Critic budget mismatch')
    values = {}
    for name in ARMS:
        r = row['results'][name]
        if name != 'B0':
            factor = 2 if name.endswith('_long') else 1
            if (r['compute']['mac'] != mac*factor or r['compute']['updates'] != 360*factor
                    or r['compute']['pools'] != 207360*factor or len(r['trace']) != 30*factor
                    or not np.isfinite(r['trace']).all() or checkpoint['paths'][name].shape != (9, 720, 2)):
                raise ValueError(f'Unmatched training budget {stem}/{name}')
        g = r['greedy']
        p = np.asarray(g['p'])
        np.testing.assert_array_equal((p >= .5) == row['goals'], g['success'])
        np.testing.assert_allclose((p - row['goals'])**2, g['final'], atol=1e-6)
        metrics = {k: np.asarray(g[k]).reshape(-1, 3).mean(1) if k in g else np.asarray(r[k])
                   for k in OUTCOMES}
        combined = np.column_stack(list(metrics.values()))
        if (combined.shape != (240, len(OUTCOMES)) or not np.isfinite(combined).all()
                or combined.min() < -1e-5 or combined.max() > 1.0001):
            raise ValueError('Invalid outcomes')
        values[name] = np.stack([combined[rooms[::3] == room].mean(0) for room in ROOMS])
    if row['results']['critic']['estimate'] != row['results']['energy']['estimate']:
        raise ValueError('KL used a different estimator')
    return row, estimates, values


def panel(args, task, text):
    rows, credit, policy = zip(*(read(args, task, seed) for seed in SEEDS))
    for metric in ('room', 'route', 'mask', 'site', 'goals', 'reset'):
        for row in rows[1:]:
            np.testing.assert_array_equal(rows[0][metric], row[metric])
    values = {k: np.stack([s[k] for s in policy]) for k in ARMS}
    estimates = {k: np.stack([s[k] for s in credit]) for k in ('exact', 'sampled', 'critic')}
    out = dict(jobs=[r['job'] for r in rows], estimates={}, policy={}, differences={})
    text.extend([f'## {TASKS[task]}', '',
                 '| Cost estimate | Relative MAE | Ranking accuracy | Ranked pairs |',
                 '|---|---:|---:|---:|'])
    for k, data in estimates.items():
        out['estimates'][k] = {m: summarize(data[:, :, i]) for i, m in
                               enumerate(('relative_mae', 'ranking', 'ranked_fraction'))}
        mean = data.mean((0, 1))
        text.append(f'| {LABEL[k]} | {mean[0]:.5f} | {mean[1]:.2%} | {mean[2]:.2%} |')
    d = estimates['critic'] - estimates['sampled']
    out['estimates']['critic_minus_sampled'] = {k: summarize(d[:, :, i]) for i, k in
                                               enumerate(('relative_mae', 'ranking'))}
    estimate_diff = out['estimates']['critic_minus_sampled']
    text.extend(['', f"Critic minus rollouts gives relative MAE {fmt(estimate_diff['relative_mae'])} "
                 f"and ranking accuracy {fmt(estimate_diff['ranking'], True)} points.", '',
                 '| Policy | Greedy success | Greedy final Brier | Stochastic mixed Brier | Original view survives | Any site match |',
                 '|---|---:|---:|---:|---:|---:|'])
    for name in ARMS:
        mean = values[name].mean((0, 1))
        out['policy'][name] = {k: summarize(values[name][:, :, i]) for i, k in enumerate(OUTCOMES)}
        if name in ('energy', 'exact_kl'):
            kl = np.asarray([r['results'][name]['projection_kl'] for r in rows])
            out['policy'][name]['projection_kl'] = summarize(kl.reshape(3, 5, 48).mean(2))
        text.append(f'| {LABEL[name]} | {mean[0]:.2%} | {mean[1]:.5f} | {mean[2]:.5f} | '
                    f'{mean[4]:.2%} | {mean[5]:.2%} |')
    text.extend(['', 'Mean KL from the target update to the fitted actor on B0 development prefixes '
                 f"was {out['policy']['energy']['projection_kl']['mean']:.5f} nats for the critic "
                 f"and {out['policy']['exact_kl']['projection_kl']['mean']:.5f} for exact costs.", '',
                 '| First minus second | Success, points [95%] | Greedy Brier [95%] | Mixed Brier [95%] | Survival, points [95%] |',
                 '|---|---:|---:|---:|---:|'])
    for a, b in PAIRS:
        diff = values[a] - values[b]
        effects = {name: summarize(diff[:, :, i]) for i, name in enumerate(OUTCOMES)}
        out['differences'][f'{a}_minus_{b}'] = effects
        text.append(f"| {LABEL[a]} − {LABEL[b]} | {fmt(effects['success'], True)} | "
                    f"{fmt(effects['final'])} | {fmt(effects['stochastic_mixed'])} | "
                    f"{fmt(effects['survival'], True)} |")
    text.append('')
    return out, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ('out', 'save'):
        ap.add_argument('--' + k, type=Path, required=True)
    args = ap.parse_args()
    panels, details, runs = {}, [], []
    for task in TASKS:
        panels[task], rows = panel(args, task, details)
        runs.extend(rows)
    fit = runs[0]['critic_compute']
    budget = runs[0]['train_budget']
    times = {k: float(np.mean([r['train_budget'][k] for r in runs])) for k in
             ('prefix_seconds', 'exact_seconds', 'sampled_seconds')}
    times['critic_fit'] = float(np.mean([r['critic_compute']['seconds'] for r in runs]))
    for name in G.ARMS:
        times[name] = float(np.mean([r['results'][name]['compute']['seconds'] for r in runs]))
    intro = ['# Estimating the costs of later deletions', '',
             'Three paired seeds in five development kitchens per task. The RGB world model and initial policy '
             'are frozen for labelling. All arms improve that policy once on identical sampled prefixes. '
             'Greedy commands use verified physical transitions. The primary comparison is critic + KL minus '
             'critic. Intervals resample rooms, conditioning on these seeds. '
             '[Protocol](../roadmap_20261212/scalability.md) · [Paired estimates and compute](summary.json)', '',
             'Ranks exclude true pairwise gaps ≤ 0.000001. Predicted ties receive half credit. Survival is the '
             'probability that an initial requested-site view still occupies a final slot given that it survived '
             'the first drop. The last column allows any view of the requested site under greedy deployment.', '',
             f"Shared training prefixes required {budget['common_pools']:,} pool scores. The exact reference used "
             f"{budget['exact_pools']:,} additional B0 pool scores ({times['exact_seconds']:.2f} s). "
             f"Four continuations for each candidate used {budget['sampled_pools']:,} ({times['sampled_seconds']:.2f} s). "
             'The sampled approach evaluates more pools on this small graph. All costs use shared, cached world model outcomes.', '',
             f"Each 360-update actor or critic fit used {fit['mac']:,} linear MACs. "
             'The critic and KL policies each pay for the critic plus their actor. The 720-update controls '
             'match that training budget. Cost evaluation, labels, and optimizer work are separate. '
             'Runtime figures are averages across the six CPU jobs.', '']
    result = dict(report_job=os.getenv('SLURM_JOB_ID'), seeds=SEEDS, rooms=ROOMS.tolist(),
                  tasks=panels, mean_seconds=times, training_label_budget=budget, fit=fit)
    (args.out / 'summary.json').write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
    (args.out / 'summary.md').write_text('\n'.join(intro + details))
    print('\n'.join(details))


if __name__ == '__main__':
    main()
