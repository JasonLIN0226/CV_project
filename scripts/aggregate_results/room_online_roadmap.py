"""Paired between-episode adaptation analysis using verified live actions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ('frozen', 'selector', 'model', 'joint', 'offline_selector', 'offline_model', 'offline_joint',
        'summary', 'recent')
LABELS = ('Frozen', 'Online selector', 'Online world model', 'Online joint',
          'Offline selector', 'Offline world model', 'Offline joint', '15-byte summary', 'Recent')
SEEDS = ('17', '29', '43')
BOOT = np.random.default_rng(20261212).integers(0, 5, (20000, 5))


def estimate(values):
    paired = values.reshape(5, -1).mean(1)
    lo, hi = np.quantile(paired[BOOT].mean(1), [.025, .975])
    return dict(mean=float(paired.mean()), ci95=[float(lo), float(hi)], by_pair=paired.tolist())


def interval(record):
    lo, hi = record['ci95']
    return f"{100*record['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def committed(records):
    digest = hashlib.sha256()
    for event in records:
        copy = {k: event[k] for k in ('step', 'room', 'request', 'reset')}
        copy['choices'] = {s: {k: d[k] for k in ('p', 'command')} for s, d in event['choices'].items()}
        digest.update((json.dumps(copy, allow_nan=False) + '\n').encode())
    return digest.hexdigest()


def gather(args):
    rows = {}
    for path in sorted(args.out.glob('online_[0-9]*.json')):
        doc = json.loads(path.read_text())
        if doc.get('array') == args.array and doc['mode'] == 'run':
            if doc['index'] in rows:
                raise ValueError('Duplicate stream')
            rows[doc['index']] = doc
    if set(rows) != set(range(5)):
        raise ValueError(f'Incomplete array {args.array} with indices {sorted(rows)}')
    protocol = hashlib.sha256((args.out / 'online_protocol.md').read_bytes()).hexdigest()
    rewards, predictions = np.empty((5, 3, 72, len(ARMS))), np.empty((5, 3, 72, len(ARMS)))
    commands, count, changes = np.empty_like(rewards), 0, 0
    for i, d in rows.items():
        if (len(d['records']) != 72 or d['protocol_sha256'] != protocol or
                any(d[k] != rows[0][k] for k in ('unity', 'checkpoint_sha256', 'code_sha256'))):
            raise ValueError('Inconsistent stream population, protocol or initialization')
        if committed(d['records']) != d['committed_sha256']:
            raise ValueError('Committed forecasts differ from final records')
        for seed in SEEDS:
            for name in ARMS[:7]:
                stats = d['training'][seed][name]
                if (stats['updates'], stats['examples']) != ((0, 0) if name == 'frozen' else (72, 548)):
                    raise ValueError('Mismatched training work')
        for step, r in enumerate(d['records']):
            if r['step'] != step or r['room'] != i + (21 if 24 <= step < 48 else 1):
                raise ValueError('Incorrect shift')
            count += len(r['verified_after'])
            changes += sum(int(k) != r['reset'] for k in r['verified_after'])
            for j, seed in enumerate(SEEDS):
                choice = r['choices'][seed]
                for k, arm in enumerate(ARMS):
                    p, a, y = (choice[field][arm] for field in ('p', 'command', 'reward'))
                    correct = (r['arrangement'] >> r['request']) & 1
                    if (not 0 <= p <= 1 or a != int(p >= .5) or r['verified_after'][str(a)] != a
                            or y != int(a == correct)):
                        raise ValueError('Invalid physical choice, outcome or restoration score')
                    predictions[i, j, step, k], commands[i, j, step, k], rewards[i, j, step, k] = p, a, y
    for arm in range(1, 4):
        np.testing.assert_array_equal(predictions[:, :, 0, 0], predictions[:, :, 0, arm])
    brier = (np.where(commands == 1, predictions, 1-predictions) - rewards)**2
    return rows, rewards, brier, count, changes, commands


def summarize(y, b):
    blocks = y.reshape(5, 3, 9, 8).mean(-1)
    reached = blocks[:, :, 3:6] >= blocks[:, :, 2:3]
    delay = np.where(reached.any(-1), 8*(1+reached.argmax(-1)), 32)
    return dict(
        source=estimate(y[:, :, :24]), shift=estimate(y[:, :, 24:48]), back=estimate(y[:, :, 48:]),
        first_action=estimate(y[:, :, 0]), first_after_shift=estimate(y[:, :, 24]),
        first_back=estimate(y[:, :, 48]), cumulative=estimate(y.sum(-1)), brier=estimate(b),
        shift_brier=estimate(b[:, :, 24:48]), shift_by_seed=y[:, :, 24:48].mean((0, 2)).tolist(),
        success_by_block=[estimate(blocks[:, :, i]) for i in range(9)],
        gain_per_interaction=estimate((blocks[:, :, 5] - blocks[:, :, 3])/16),
        return_minus_source=estimate(blocks[:, :, 6] - blocks[:, :, 2]),
        end_minus_source=estimate(blocks[:, :, 8] - blocks[:, :, 2]),
        recovery={str(n) if n < 32 else 'censored': int((delay == n).sum()) for n in (8, 16, 24, 32)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--array', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    rows, y, b, count, changes, commands = gather(args)
    summary, comparisons = {}, {}
    for k, key in enumerate(ARMS):
        rec = summarize(y[..., k], b[..., k])
        rec['different_commands'] = int((commands[..., k] != commands[..., 0]).sum())
        if key in ARMS[:7]:
            rec['update_seconds'] = np.mean([r['training'][seed][key]['seconds']
                                             for r in rows.values() for seed in SEEDS]).item()
        summary[key] = rec
    for k in (1, 2, 3):
        for other in (0, k + 3):
            a = y[..., k] - y[..., other]
            z = b[..., k] - b[..., other]
            comparisons[ARMS[k] + '_vs_' + ARMS[other]] = dict(
                shift=estimate(a[:, :, 24:48]), source=estimate(a[:, :, :24]), back=estimate(a[:, :, 48:]),
                all_visits=estimate(a), shift_brier=estimate(z[:, :, 24:48]), brier=estimate(z))
    stem = 'online_results_' + args.array
    report = dict(summary=summary, comparisons=comparisons, seeds=SEEDS, verified_commands=count,
                  changes=changes, jobs={i: r['job'] for i, r in rows.items()},
                  timings=[r['timings'] for r in rows.values()], array=args.array, protocol=rows[0]['protocol_sha256'])
    contrast = comparisons['joint_vs_offline_joint']['shift']
    lines = ['# Between-episode adaptation in AI2-THOR', '',
             f"**Joint online minus matched offline destination success was {interval(contrast)} percentage points.** "
             'Intervals use 20,000 paired resamples of five source–destination layout pairs. Three model seeds '
             'repeat each sequence. The independent unit is the layout pair. All layouts are development data.', '',
             f"The five 72-visit streams used {count} verified restoration commands, including {changes} changes "
             'of state. All forecasts preceded action. Identical commands within a visit shared a transition. '
             'Fresh walkthroughs use recorded RGB views. The robot executed selected commands live in Unity.', '',
             '| Policy | Source | Destination | Return | Reward /72 | Brier | Changed commands vs frozen /1080 | Mean update time per stream (s) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, label in zip(ARMS, LABELS):
        d = summary[name]
        lines.append(f"| {label} | {d['source']['mean']:.1%} | {d['shift']['mean']:.1%} | {d['back']['mean']:.1%} | "
                     f"{d['cumulative']['mean']:.2f} | {d['brier']['mean']:.4f} | {d['different_commands']} | "
                     f"{d.get('update_seconds', 0.):.2f} |")
    lines += ['', '## Paired change in restoration success, percentage points [95%]', '',
              '| Online rule | Reference | Destination | All visits |', '|---|---|---:|---:|']
    for k, record in comparisons.items():
        a, b = k.split('_vs_')
        lines.append(f"| {LABELS[ARMS.index(a)]} | {LABELS[ARMS.index(b)]} | "
                     f"{interval(record['shift'])} | {interval(record['all_visits'])} |")
    lines += ['', '## Adaptation across the three phases', '',
              'Each block contains eight visits. Recovery counts indicate the first destination block '
              'to reach the last source block’s success, across 15 stream–seed combinations. '
              'The last count is right-censored. Return change compares the first return block to the '
              'last source block. This is a descriptive forgetting check.', '',
              '| Policy | Source blocks (%) | Destination blocks (%) | Return blocks (%) | Destination pp / visit | Recovery by 8, 16, 24, censored | Return change, pp |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, label in zip(ARMS, LABELS):
        d = summary[name]
        blocks = [f"{100*x['mean']:.1f}" for x in d['success_by_block']]
        stages = ' | '.join(', '.join(blocks[i:i+3]) for i in (0, 3, 6))
        recovery = ', '.join(map(str, d['recovery'].values()))
        lines.append(f"| {label} | {stages} | {100*d['gain_per_interaction']['mean']:+.2f} | "
                     f"{recovery} | {interval(d['return_minus_source'])} |")
    lines += ['', 'Every adaptive arm and its corresponding offline control used 72 updates over 548 episode '
              'examples per seed and stream. Online updates occurred only after acting. The separate replay '
              'buffer held at most eight trajectories. The source layout was seen during pretraining. '
              'The destination simultaneously changed layout and late-request probabilities.', '',
              f'[Protocol](online_protocol.md) · [Estimates, seeds and timing]({stem}.json)']
    (args.out / (stem + '.json')).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.out / (stem + '.md')).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
