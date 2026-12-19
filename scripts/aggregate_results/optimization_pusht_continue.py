"""Compare continued B0 supervision with B3/B4 on complete paired PushT grids."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from .pusht_learned_comparison import FAMILIES, IDS, SEEDS
else:
    from pusht_learned_comparison import FAMILIES, IDS, SEEDS


READERS = {'first': SEEDS[:1], 'interim': SEEDS[:2], 'cross': SEEDS}
VARIANTS = {'v5b': 'Clean', 'v5c': 'Distractors'}
OBJECTIVES = {'terminal': 'Final query only', 'dense': 'Mixed feedback'}
ARMS = ('B0', 'B0_more', 'B3', 'B4')
PAIRS = [('B3', 'B0_more'), ('B4', 'B0_more'), ('B0_more', 'B0'), ('B3', 'B0'), ('B4', 'B0')]
METRICS = ('final', 'early', 'mixed', 'retention', 'stochastic_final', 'abs_gap',
           'common_one', 'common_point_three', 'common_point_one')


def metrics(values):
    x = np.asarray(values, dtype=float)
    if (x.shape != (96, 5, 3) or not np.isfinite(x).all() or x.min() < 0
            or x[:, :, 2].max() > 1.00002 or not np.isin(x[:, -1, 2], [0, 1]).all()):
        raise ValueError('Invalid PushT forecast or cue retention')
    final, early, cue = x[:, -1].T
    return np.column_stack([final, early, (final + early) / 2, cue, x[:, 0, 0],
                            abs(x[:, 0, 0] - final), x[:, 1:4, 0]])


def read(args, variant, objective, reader, actor):
    key = Path(variant) / f'reader_{reader}' / f'actor_{actor}'
    base, out = args.base_out / key, args.out / key
    rebuilt = (args.exception == 'rebuilt' and
               (variant, objective, reader, actor) == ('v5c', 'terminal', 29, 17))
    if rebuilt:
        archive = json.loads((base / 'warm_terminal.json').read_text())
        base = args.base_out.parent / 'optimization_pusht_rebuilt_20261212' / key
        out = args.out.parent / 'optimization_continue_rebuilt_20261212' / key
    warm = json.loads((base / f'warm_{objective}.json').read_text())
    more = json.loads((out / f'B0_more_{objective}.json').read_text())
    common = dict(variant=variant, reader=reader, actor=actor, reader_sha256=warm['reader_sha256'],
                  train=2880, validation=96, complete=True, torch=warm['torch'])
    evaluation = dict(ids=IDS, family=FAMILIES, evaluation=['train_temperature', '1', '0.3', '0.1', 'greedy'],
                      columns=['terminal', 'early', 'retention'])
    start = dict(objective=objective, teacher=warm['sha256'])

    def check(record, **expected):
        for k, v in expected.items():
            if record[k] != v:
                raise ValueError(f'{key} {objective} mismatched {k}')

    check(warm, **common, objective=objective)
    if rebuilt:
        check(archive, **common, objective=objective)
        check(more, rebuilt_pair=True, historical_sha256=archive['sha256'])
    check(more, **common, **evaluation, **start, arm='B0_more', replay_verified=True,
          cpus=warm['cpus'], records=warm['states'][-1], dp_steps=1350)
    if not (more['pool_mac'] > 0 and more['target_mac'] > 0
            and more['actual_mac'] == more['pools'] * more['pool_mac']
            and 2 * abs(more['actual_mac'] - more['target_mac']) <= more['pool_mac']
            and sum(h['pools'] for h in more['history']) == more['pools']
            and sum(h['updates'] for h in more['history']) == more['updates']
            and all(h['updates'] == (h['pools'] + 1023) // 1024 for h in more['history'])):
        raise ValueError(f'{key} {objective} unmatched training budget')
    scores = {'B0': metrics(more['initial']), 'B0_more': metrics(more['final'])}
    receipt = dict(reader=reader, actor=actor, reader_sha256=warm['reader_sha256'], torch=warm['torch'],
                   B0={k: warm[k] for k in ('job', 'sha256', 'seconds', 'updates')},
                   B0_more={k: more[k] for k in ('job', 'sha256', 'cpus', 'seconds', 'updates',
                                                 'replay_seconds', 'record_sha256', 'records', 'pools',
                                                 'pool_mac', 'actual_mac', 'target_mac', 'warm_mac')})
    if rebuilt:
        receipt['replaced_archive_sha256'] = archive['sha256']
    for arm in ('B3', 'B4'):
        source = (base / f'{arm}_{objective}.json').read_bytes()
        dp = json.loads(source)
        cpu = json.loads((out / f'{arm}_{objective}_cpu.json').read_text())
        check(cpu, **common, **evaluation, **start, arm=arm, cpus=more['cpus'],
              source_sha256=hashlib.sha256(source).hexdigest())
        check(dp, **common, **evaluation, updates=more['dp_steps'])
        check(dp['metadata'], **start, arm=arm)
        if len(dp['history']) != 31 or dp['history'][-1]['tau'] != (1. if arm == 'B3' else .1):
            raise ValueError(f'{key} {arm} {objective} unexpected DP schedule')
        scores[arm] = metrics(cpu['final'])
        gpu = metrics(dp['final'])
        drift = np.abs(scores[arm][:, [0, 1, 3]] - gpu[:, [0, 1, 3]])
        np.testing.assert_allclose(drift.max(), cpu['max_greedy_diff'], atol=1e-7)
        receipt[arm] = dict(job=dp['job'], gpu=dp['gpu'], seconds=dp['seconds'], updates=dp['updates'],
                            sha256=cpu['sha256'], cpu_job=cpu['job'], source_sha256=cpu['source_sha256'],
                            max_greedy_diff=float(drift.max()), gpu_final=float(gpu[:, 0].mean()),
                            max_final_diff=float(drift[:, 0].max()))
    return scores, receipt


def estimate(x, draws):
    family = x.mean(0)
    low, high = np.quantile(family[draws].mean(1), [.025, .975], axis=0)
    return {m: dict(mean=float(family[:, j].mean()), ci95=[float(low[j]), float(high[j])],
                    by_family=family[:, j].tolist(), by_seed=x[:, :, j].mean(1).tolist())
            for j, m in enumerate(METRICS)}


def panel(args, variant, objective, draws):
    pairs = list(itertools.product(READERS[args.stage], SEEDS))
    if args.exception == 'omit' and (variant, objective) == ('v5c', 'terminal'):
        pairs.remove((29, 17))
    raw, receipts = zip(*(read(args, variant, objective, r, a) for r, a in pairs))
    for reader in READERS[args.stage]:
        if len({r['reader_sha256'] for r in receipts if r['reader'] == reader}) != 1:
            raise ValueError(f'Inconsistent predictor for {variant} reader {reader}')
    scores = {arm: np.stack([s[arm] for s in raw]).reshape(len(pairs), 32, 3, len(METRICS)).mean(2)
              for arm in ARMS}
    methods = {arm: estimate(x, draws) for arm, x in scores.items()}
    contrasts = {f'{a}_minus_{b}': estimate(scores[a] - scores[b], draws) for a, b in PAIRS}
    return dict(seeds=pairs, receipts=receipts, methods=methods, contrasts=contrasts)


def interval(d):
    low, high = d['ci95']
    return f"{d['mean']:+.5f} [{low:+.5f}, {high:+.5f}]"


def describe(lines, title, result):
    lines.extend([f'## {title}', '',
                  '| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |',
                  '|---|---:|---:|---:|---:|---:|'])
    for arm, row in result['methods'].items():
        mean = {m: d['mean'] for m, d in row.items()}
        lines.append(f"| {arm} | {mean['final']:.5f} | {mean['early']:.5f} | {mean['mixed']:.5f} | "
                     f"{mean['retention']:.2%} | {mean['stochastic_final']:.5f} |")
    lines.extend(['', '| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |',
                  '|---|---:|---:|---:|---:|'])
    for a, b in PAIRS:
        d = result['contrasts'][f'{a}_minus_{b}']
        lines.append(f"| {a} − {b} | {interval(d['final'])} | {interval(d['early'])} | "
                     f"{interval(d['mixed'])} | {interval(d['retention'])} |")
    lines.extend(['', '#### Deployment sensitivity', '',
                  'The same weights are rescored at each temperature. Values are final MSE changes '
                  'against continued supervision. The greedy column remains primary.', '',
                  '| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |',
                  '|---|---:|---:|---:|---:|'])
    for arm in ('B3', 'B4'):
        d = result['contrasts'][arm + '_minus_B0_more']
        cells = [interval(d[k]) for k in ('common_one', 'common_point_three', 'common_point_one', 'final')]
        lines.append(f"| {arm} − B0_more | " + " | ".join(cells) + " |")
    lines.append('')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base-out', type=Path, required=True)
    parser.add_argument('--stage', choices=READERS, default='first')
    parser.add_argument('--objective', choices=(*OBJECTIVES, 'both'), default='both')
    parser.add_argument('--variant', choices=VARIANTS, help='Report one complete rendering separately')
    parser.add_argument('--exception', choices=('strict', 'omit', 'rebuilt'), default='strict')
    args = parser.parse_args()
    name = f'{args.stage}_{args.objective}'
    variants = [args.variant] if args.variant else VARIANTS
    if args.variant:
        name += '_' + args.variant
    readers = READERS[args.stage]
    scope = 'Full seed grid' if args.stage == 'cross' else 'Interim seed grid'
    objectives = OBJECTIVES if args.objective == 'both' else [args.objective]
    note = ''
    if args.exception != 'strict':
        if 29 not in readers or 'terminal' not in objectives or 'v5c' not in variants:
            parser.error('The replay exception applies only to the v5c terminal reader 29 grid')
        name += '_' + args.exception
        if args.exception == 'omit':
            scope = 'Verified historical pairs only'
            note = ('**One missing pair.** For the terminal distractor condition only, all arms omit '
                    'reader 29 with selector 17 because supervised training did not reproduce the archived '
                    'checkpoint exactly. Each remaining seed pair has equal weight. ')
        else:
            scope = 'Rebuilt checkpoint sensitivity analysis'
            note = ('**Rebuilt pair.** Only the terminal distractor comparison for reader 29 and '
                    'selector 17 uses a new B0. All continuations for this pair use that same B0. '
                    'Other pairs use the original archives. ')
    draws = np.random.default_rng(20261212).integers(0, 32, (20000, 32))
    panels = {o: {v: panel(args, v, o, draws) for v in variants} for o in objectives}
    lines = [f'# PushT continued supervision versus exact DP · {scope}', '',
             note + f"Reader seeds {', '.join(map(str, readers))}. Selector seeds 17, 29 and 43. "
             'The primary comparison is **B3 minus B0_more** with final-query feedback, using greedy forecast '
             'MSE averaged over +6 and +12. Mixed feedback is secondary. A negative difference favors DP. '
             'Robot success was not measured.', '',
             '| Development set | Feedback | B3 minus B0_more, final MSE [95%] | B4 minus B0_more [95%] |',
             '|---|---|---:|---:|']
    for obj, group in panels.items():
        for variant, result in group.items():
            d = result['contrasts']
            lines.append(f"| {VARIANTS[variant]} | {OBJECTIVES[obj]} | {interval(d['B3_minus_B0_more']['final'])} "
                         f"| {interval(d['B4_minus_B0_more']['final'])} |")
    lines.extend(['', 'All methods use one objective-specific supervised checkpoint (B0) per seed pair. '
                  'B0_more continues cross-entropy training on its reconstructed final soft-label dataset. '
                  'B3 optimizes exact expected prediction loss at temperature 1. B4 anneals from 1 to 0.1. '
                  'All final checkpoints deploy greedily on the same CPU evaluator. The stochastic column '
                  'uses the final training temperature. Differences include both training targets and state coverage.', '',
                  'A cell favors B3 only when the paired interval lies below zero. Check B3 against unchanged '
                  'B0 separately, since both continuations can worsen the starting forecast.', '',
                  'Intervals use 20,000 paired resamples of 32 development families. Each family averages '
                  'three siblings and all matched seeds. Intervals condition on these fits, with no adjustment '
                  f'for multiple comparisons. [Protocol](protocol.md) · [Seed and family details]({name}.json)', ''])
    receipts = []
    for obj, group in panels.items():
        for variant, result in group.items():
            describe(lines, f'{VARIANTS[variant]} · {OBJECTIVES[obj]}', result)
            receipts.extend(result['receipts'])
    lines.extend(['## Additional training after B0', '',
                  'The matched budget counts selector linear multiply–accumulates (MACs), within half a '
                  'supervised pool. It excludes optimizer arithmetic, non-linear operations, cached reader '
                  'tables and data movement. Each fit verifies its designated B0 checkpoint. B0 training '
                  'and reconstruction are excluded from additional fit times. Hardware and update counts differ.', '',
                  '| Arm | Training device | Mean updates | Mean selector MACs | Mean seconds |',
                  '|---|---|---:|---:|---:|'])
    for arm in ('B0_more', 'B3', 'B4'):
        device = 'CPU' if arm == 'B0_more' else ', '.join(sorted({r[arm]['gpu'] for r in receipts}))
        budget = 'actual_mac' if arm == 'B0_more' else 'target_mac'
        macs = np.mean([r['B0_more'][budget] for r in receipts])
        steps = np.mean([r[arm]['updates'] for r in receipts])
        seconds = np.mean([r[arm]['seconds'] for r in receipts])
        lines.append(f'| {arm} | {device} | {steps:,.1f} | {macs:,.0f} | {seconds:.2f} |')
    drift = max(r[a]['max_final_diff'] for r in receipts for a in ('B3', 'B4'))
    lines.extend(['', f'Largest absolute change in a greedy final MSE from GPU to CPU scoring was {drift:.6g}.'])
    report = dict(job=os.getenv('SLURM_JOB_ID'), stage=args.stage, objective=args.objective, exception=args.exception,
                  families=FAMILIES[::3], readers=readers, actors=SEEDS, panels=panels)
    (args.out / f'{name}.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.out / f'{name}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
