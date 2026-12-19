"""Post-hoc exact stochastic deployment scores for the frozen terminal AI2-THOR selectors."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.room_learned_comparison import DRAWS, ROOMS, SEEDS, TASKS
from scripts.aggregate_results.room_supervised_continue import ARMS
from scripts.train_scorer import room_exact_dp as D
from scripts.train_scorer import room_feedback as H
from scripts.train_scorer.room_feedback_reprice import score


RULES = ('greedy', 'stochastic')
METRICS = ('success', 'final')


def terminal_values(db, values, goals, commands):
    prices = []
    for j in range(1, H.T - H.R):
        for i in range(j):
            forecast = H.forecasts(db, values, H.T - 1, np.array([i, j]))[:, 0]
            outcome = commands[np.arange(len(goals)), (forecast >= .5).astype(int)]
            prices.append(np.column_stack([outcome == goals, (forecast - goals)**2]))
    return torch.from_numpy(np.stack(prices, axis=1)).double()


def expected(model, x, branches, prices):
    logits = model(x.flatten(0, 1)).reshape(len(x), -1, 3).double()
    probabilities = logits.softmax(-1).split([len(b) for b in branches], dim=1)
    mass = logits.new_ones((len(x), 1))
    for branch, prob in zip(branches, probabilities):
        idx = branch.reshape(1, -1).expand(len(x), -1)
        mass = logits.new_zeros((len(x), int(branch.max()) + 1)).scatter_add_(
            1, idx, (mass[:, :, None] * prob).flatten(1))
        torch.testing.assert_close(mass.sum(1), logits.new_ones((len(x),)), atol=1e-12, rtol=0)
    result = (mass[:, :, None] * prices).sum(1)
    reference = D.risk(logits, branches, [0.] * (len(branches) - 1) + [prices[:, :, 1]])
    torch.testing.assert_close(result[:, 1], reference, atol=1e-12, rtol=0)
    return result.numpy()


@torch.inference_mode()
def rescore(args, task, seed, table):
    stem = f'{task}-{seed}'
    row = json.loads((args.out / f'{stem}.json').read_text())
    checkpoint = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    archive = args.save / f'{stem}.pt'
    if (row['task'], row['seed'], row['checkpoint_sha256']) != (
            task, seed, hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
        raise ValueError(f'Unmatched checkpoint for {stem}')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    saved = torch.load(archive, map_location='cpu', weights_only=True)
    worlds = {r: w for r, w in H.rooms(args.work, task).items() if r in ROOMS}
    reader = H.SiteReader()
    reader.load_state_dict(weights['reader'])
    reader.eval()
    for w in worlds.values():
        w['read'] = reader(H.images(w['rgb'])).sigmoid().reshape(8, 6).numpy()
    val = H.make_examples(worlds, 'val')
    values = H.sensors(worlds, val)
    features = H.frame_features(val, values)
    goals = val['state'][np.arange(len(values)), val['goal']]
    reset = val['route'] % 2
    for key in ('room', 'route', 'mask'):
        np.testing.assert_array_equal(val[key], row[key])
    np.testing.assert_array_equal(np.sort(val['room']), np.repeat(ROOMS, 144))
    np.testing.assert_array_equal([val['goal'], goals, reset], [row['site'], row['goals'], row['reset']])
    commands = np.array([[table[(task, rm, start, site, a)] for a in (0, 1)]
                         for rm, start, site in zip(val['room'], reset, val['goal'])])
    prices = terminal_values(val, values, goals, commands)
    branches, x = D.graph(features)
    scores = {rule: {} for rule in RULES}
    errors = {}
    for arm in ARMS:
        name = arm + '_terminal'
        state = weights['selectors']['terminal'] if arm == 'b0' else saved['fits'][name]
        model = D.selector(x.shape[-1], seed, state).eval()
        path = H.roll(features, np.random.default_rng(seed + 1), 'learned', model)[1]
        np.testing.assert_array_equal(np.stack(path), saved['paths'][name].numpy())
        p, final, early, hit = score(val, values, path)
        success = commands[np.arange(len(goals)), (p >= .5).astype(int)] == goals
        recorded = row['methods'][name]
        for k, v in [('success', success), ('hit', hit)]:
            np.testing.assert_array_equal(v, recorded[k])
        for k, v in [('p', p), ('final', final), ('early', early)]:
            np.testing.assert_allclose(v, recorded[k], atol=1e-6, rtol=0)
        errors[arm] = float(np.max(np.abs(final - recorded['final'])))
        greedy = np.column_stack([success, final])
        indices = H.pair_idx(*path[-1].T)
        np.testing.assert_allclose(greedy, prices[np.arange(len(goals)), indices].numpy(), atol=1e-6)
        stochastic = expected(model, x, branches, prices)
        for rule, a in zip(RULES, (greedy, stochastic)):
            scores[rule][arm] = np.stack([a[val['room'] == r].mean(0) for r in ROOMS])
    print(stem, 'greedy paths and outcomes verified', errors, flush=True)
    return scores, dict(seed=seed, fit_job=row['job'], checkpoint_sha256=row['checkpoint_sha256'],
                        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                        max_greedy_brier_error=errors)


def summary(x):
    rooms = x.mean(0)
    low, high = np.quantile(rooms[DRAWS].mean(1), [.025, .975], axis=0, method='inverted_cdf')
    return {m: dict(mean=float(rooms[:, i].mean()), ci95=[float(low[i]), float(high[i])],
                    by_seed_room=x[:, :, i].tolist()) for i, m in enumerate(METRICS)}


def interval(value, scale, digits):
    estimate, low, high = [scale * n for n in (value['mean'], *value['ci95'])]
    return f'{estimate:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'save', 'out'):
        ap.add_argument('--' + key, type=Path, required=True)
    args = ap.parse_args()
    table = D.transitions(args.out.parent / 'room_feedback_20261211/deployment.json')
    report = dict(job=os.getenv('SLURM_JOB_ID'), rooms=ROOMS.tolist(), seeds=SEEDS, tau=1,
                  objective='terminal', sources={}, tasks={})
    lines = ['# AI2-THOR · Does stochastic deployment change the comparison?', '',
             'Post-hoc diagnostic on the [same terminal-trained selectors](README.md). All four selectors '
             'use the archived frozen RGB reader and the same 720 development requests per task and seed. '
             'Greedy paths and scores were checked against every saved request.', '',
             'Stochastic deployment samples each drop at temperature 1. Forward dynamic programming '
             'integrates all nine decisions exactly. Each final memory is scored before averaging, including '
             'the thresholded command and recorded simulator transition. Higher success and lower final '
             'Brier error are better.', '']
    for task, title in TASKS.items():
        cells, report['sources'][task] = zip(*(rescore(args, task, s, table) for s in SEEDS))
        result = report['tasks'][task] = {}
        lines.extend([f'## {title}', '', '| Deployment | Selector | Success | Final Brier |',
                      '|---|---|---:|---:|'])
        contrasts = ['| Deployment | Contrast | Success, points [95%] | Brier change [95%] |',
                     '|---|---|---:|---:|']
        for rule in RULES:
            scores = {a: np.stack([c[rule][a] for c in cells]) for a in ARMS}
            methods = {a: summary(x) for a, x in scores.items()}
            diffs = {}
            for arm, values in methods.items():
                lines.append(f"| {rule} | {ARMS[arm]} | {values['success']['mean']:.2%} | "
                             f"{values['final']['mean']:.5f} |")
            for baseline in ('continued', 'b0', 'original_batch'):
                d = diffs['dp_minus_' + baseline] = summary(scores['dp'] - scores[baseline])
                contrasts.append(f"| {rule} | DP − {ARMS[baseline]} | {interval(d['success'], 100, 2)} | "
                                 f"{interval(d['final'], 1, 5)} |")
            result[rule] = dict(methods=methods, contrasts=diffs)
        lines.extend(['', *contrasts, ''])
    lines.append('Intervals use all 3,125 ordered paired resamples of five development rooms, averaging '
                 'three fitted seeds within room. These comparisons are exploratory and unadjusted. '
                 '[Room and seed scores](stochastic.json)')
    (args.out / 'stochastic.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.out / 'stochastic.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
