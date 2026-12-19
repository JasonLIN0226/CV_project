"""Report complete, paired PushT supervision × feedback × optimization grids."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import optimization_pusht_continue as C
else:
    import optimization_pusht_continue as C


RUNS = Path(__file__).resolve().parents[2] / 'runs'
SCHEDULE = {'terminal': 'Final', 'dense': 'Mixed'}
GRID = tuple(itertools.product(SCHEDULE, repeat=2))
EXCEPTION = ('v5c', 29, 17)
DRAW_SEED = 20261212
DRAWS = 20000
EFFECTS = {
    'objective_at_terminal': 'Switch feedback after a final start',
    'objective_at_dense': 'Switch feedback after a mixed start',
    'start_at_terminal': 'Switch start with final feedback',
    'start_at_dense': 'Switch start with mixed feedback',
    'objective': 'Switch feedback, averaged over starts',
    'start': 'Switch start, averaged over feedback',
    'interaction': 'Feedback effect at mixed start − at final start',
}


def effects(gains):
    tt, tm, mt, mm = (gains[key] for key in GRID)
    return dict(objective_at_terminal=tm-tt, objective_at_dense=mm-mt,
                start_at_terminal=mt-tt, start_at_dense=mm-tm,
                objective=((tm-tt)+(mm-mt))/2, start=((mt-tt)+(mm-tm))/2,
                interaction=(mm-mt)-(tm-tt))


def check(record, context, **expected):
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f'{context} mismatched {key}')


def check_budget(ce, context):
    history = ce['history']
    if not (ce['pool_mac'] > 0 and ce['target_mac'] > 0
            and ce['actual_mac'] == ce['pools'] * ce['pool_mac']
            and 2 * abs(ce['actual_mac'] - ce['target_mac']) <= ce['pool_mac']
            and sum(h['pools'] for h in history) == ce['pools']
            and sum(h['updates'] for h in history) == ce['updates']
            and all(h['updates'] == (h['pools'] + 1023) // 1024 for h in history)):
        raise ValueError(f'{context} unmatched training budget')


def read_pair(args, variant, reader, actor, ce_only=False):
    key = Path(variant) / f'reader_{reader}' / f'actor_{actor}'
    common = dict(variant=variant, reader=reader, actor=actor, train=2880, validation=96, complete=True)
    evaluation = dict(ids=C.IDS, family=C.FAMILIES, evaluation=['train_temperature', '1', '0.3', '0.1', 'greedy'],
                      columns=['terminal', 'early', 'retention'])
    results, receipts = {}, {}
    for start in SCHEDULE:
        rebuilt = (variant, reader, actor) == EXCEPTION and start == 'terminal'
        source = args.out.parent / ('optimization_pusht_rebuilt_20261212' if rebuilt else 'optimization_pusht_20261212')
        warm = json.loads((source / key / f'warm_{start}.json').read_text())
        check(warm, key, **common, objective=start)
        common['reader_sha256'] = warm['reader_sha256']
        out = args.out / key / f'from_{start}'
        receipts[start] = dict(teacher=warm['sha256'], rebuilt=rebuilt, world_model=warm['reader_sha256'])
        for obj in SCHEDULE:
            context = out / f'B0_more_{obj}.json'
            ce = json.loads(context.read_text())
            spec = dict(start=start, objective=obj, teacher=warm['sha256'])
            check(ce, context, **common, **evaluation, **spec, arm='B0_more', replay_verified=True,
                  records=warm['states'][-1], dp_steps=1350)
            check_budget(ce, context)
            if len(ce['state_sha256']) != 64:
                raise ValueError(f'{context} missing training pools')
            if obj == 'terminal':
                matched = {k: ce[k] for k in ('state_sha256', 'records', 'pools', 'pool_mac', 'updates',
                                              'target_mac', 'actual_mac')}
                labels = ce['record_sha256']
                initial = np.asarray(ce['initial'])
            else:
                check(ce, context, **matched)
                np.testing.assert_array_equal(initial[:, -1], np.asarray(ce['initial'])[:, -1])
                np.testing.assert_allclose(initial, ce['initial'], atol=2e-5, rtol=1e-5)
                if labels == ce['record_sha256']:
                    raise ValueError(f'{context} identical supervised targets for both objectives')
            b0, supervised = C.metrics(ce['initial']), C.metrics(ce['final'])
            if ce_only:
                results[start, obj] = dict(B0=b0, CE=supervised)
                continue
            cpu = json.loads((out / f'B3_{obj}_cpu.json').read_text())
            raw = (out / f'B3_{obj}.json').read_bytes()
            dp = json.loads(raw)
            check(cpu, context, **common, **evaluation, **spec, arm='B3',
                  source_sha256=hashlib.sha256(raw).hexdigest(), torch=ce['torch'])
            check(dp, context, **common, **evaluation, updates=ce['dp_steps'], torch=ce['torch'])
            check(dp['metadata'], context, teacher=warm['sha256'], objective=obj, arm='B3')
            if (len(dp['history']) != 31 or any(step['tau'] != 1. or step['epoch'] != e
                                                 for e, step in enumerate(dp['history']))):
                raise ValueError(f'{context} unexpected DP schedule')
            rl = C.metrics(cpu['final'])
            drift = np.abs(rl - C.metrics(dp['final']))[:, [0, 1, 3]]
            results[start, obj] = dict(B0=b0, CE=supervised, DP=rl)
            receipts[start][obj] = dict(
                CE={k: ce[k] for k in ('sha256', 'job', 'torch', 'seconds', 'updates', 'state_sha256',
                                       'record_sha256', 'records', 'pools', 'actual_mac', 'target_mac')},
                DP=dict(job=dp['job'], device=dp.get('gpu', 'CPU'), torch=dp['torch'], updates=dp['updates'],
                        seconds=dp['seconds'], sha256=cpu['sha256'], source_sha256=cpu['source_sha256'],
                        score_job=cpu['job'], max_final_drift=float(drift[:, 0].max())))
    return results, receipts


def summarize(raw, draws):
    gains, cells = {}, {}
    policy_gain = {'CE': {}, 'DP': {}}
    for pair in GRID:
        def families(arm):
            x = np.stack([scores[pair][arm] for scores in raw])
            return x.reshape(len(raw), 32, 3, len(C.METRICS)).mean(2)
        b0, ce, dp = map(families, ('B0', 'CE', 'DP'))
        gains[pair] = ce - dp
        policy_gain['CE'][pair], policy_gain['DP'][pair] = b0 - ce, b0 - dp
        values = dict(B0=b0, CE=ce, DP=dp, CE_minus_DP=ce-dp, B0_minus_CE=b0-ce, B0_minus_DP=b0-dp)
        cells['_'.join(pair)] = {k: C.estimate(x, draws) for k, x in values.items()}
    contrasts = {k: C.estimate(x, draws) for k, x in effects(gains).items()}
    by_policy = {arm: {k: C.estimate(x, draws) for k, x in effects(gain).items()}
                 for arm, gain in policy_gain.items()}
    return dict(cells=cells, effects=contrasts, gain_over_start=by_policy)


def panel(args, variant, draws, ce_only=False):
    pairs = list(itertools.product(C.READERS[args.stage], C.SEEDS))
    if args.omit_rebuilt and variant == EXCEPTION[0] and EXCEPTION[1:] in pairs:
        pairs.remove(EXCEPTION[1:])
    raw, receipts = zip(*(read_pair(args, variant, r, a, ce_only) for r, a in pairs))
    for reader in C.READERS[args.stage]:
        if len({s['terminal']['world_model'] for (r, _), s in zip(pairs, receipts) if r == reader}) != 1:
            raise ValueError(f'{variant} inconsistent frozen world model for seed {reader}')
    if ce_only:
        def estimate(values):
            return C.estimate(np.stack(values).reshape(len(raw), 32, 3, -1).mean(2), draws)
        cells = {}
        for start in SCHEDULE:
            b0 = [s[start, start]['B0'] for s in raw]
            terminal = [s[start, 'terminal']['CE'] for s in raw]
            mixed = [s[start, 'dense']['CE'] for s in raw]
            cells[start] = dict(B0=estimate(b0), terminal=estimate(terminal), dense=estimate(mixed),
                                change=estimate(np.subtract(mixed, terminal)))
        return dict(seeds=pairs, cells=cells)
    if len({(r[s][o]['DP']['device'], r[s][o]['DP']['torch']) for r in receipts for s, o in GRID}) != 1:
        raise ValueError(f'{variant} inconsistent DP hardware or software')
    return dict(seeds=pairs, receipts=receipts, **summarize(raw, draws))


def describe_ce(lines, variant, panel):
    lines.extend([f"## {C.VARIANTS[variant]} · {len(panel['seeds'])} seed pairs", '',
                  '| Start | Metric | B0 | CE final only | CE mixed | Mixed − final only [95%] |',
                  '|---|---|---:|---:|---:|---:|'])
    for start, cell in panel['cells'].items():
        for m in ('final', 'early', 'mixed', 'retention'):
            row = [SCHEDULE[start], m] + [f"{cell[k][m]['mean']:.5f}" for k in ('B0', 'terminal', 'dense')]
            lines.append('| ' + ' | '.join(row + [C.interval(cell['change'][m])]) + ' |')
    lines.append('')


def describe(lines, variant, panel):
    lines.extend([f"## {C.VARIANTS[variant]} · {len(panel['seeds'])} seed pairs", '',
                  '| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    rows = []
    for start, obj in GRID:
        cell = panel['cells'][f'{start}_{obj}']
        prefix = f'| {SCHEDULE[start]} | {SCHEDULE[obj]} | '
        rows.append((prefix, cell))
        values = [f"{cell[arm]['final']['mean']:.5f}" for arm in ('B0', 'CE', 'DP')]
        values.extend(C.interval(cell[key]['final']) for key in ('CE_minus_DP', 'B0_minus_DP', 'B0_minus_CE'))
        lines.append(prefix + ' | '.join(values) + ' |')
    lines.extend(['', '### What changes the DP advantage?', '',
                  'Each switch goes from final-only to mixed. Positive values mean the switch increases the MSE '
                  'advantage of DP over CE. The interaction measures how much the feedback effect differs by start.', '',
                  '| Change in CE − DP | Final MSE [95%] | Early MSE [95%] | Mixed MSE [95%] |',
                  '|---|---:|---:|---:|'])
    for key, label in EFFECTS.items():
        values = [C.interval(panel['effects'][key][m]) for m in ('final', 'early', 'mixed')]
        lines.append(f'| {label} | ' + ' | '.join(values) + ' |')
    lines.extend(['', '### Which training rule drives the change?', '',
                  'These are changes in final MSE reduction relative to each starting selector. '
                  'The DP column minus the CE column gives the effect above. A negative CE change can '
                  'increase the relative advantage of DP even if its own gain stays flat.', '',
                  '| Change | DP gain over B0 [95%] | CE gain over B0 [95%] |',
                  '|---|---:|---:|'])
    for key, label in EFFECTS.items():
        values = [C.interval(panel['gain_over_start'][arm][key]['final']) for arm in ('DP', 'CE')]
        lines.append(f'| {label} | ' + ' | '.join(values) + ' |')
    lines.extend(['', '### Forecast and retention diagnostics', '',
                  '| Start | Feedback | Policy | Final MSE | Early MSE | Mixed MSE | Cue kept | Expected final MSE at τ = 1 |',
                  '|---|---|---|---:|---:|---:|---:|---:|'])
    for prefix, cell in rows:
        for arm in ('B0', 'CE', 'DP'):
            x = {m: d['mean'] for m, d in cell[arm].items()}
            lines.append(prefix + f"{arm} | {x['final']:.5f} | {x['early']:.5f} | {x['mixed']:.5f} | "
                         f"{x['retention']:.2%} | {x['stochastic_final']:.5f} |")
    lines.extend(['', '| Start | Feedback | CE − DP early MSE [95%] | CE − DP mixed MSE [95%] | CE − DP cue fraction [95%] |',
                  '|---|---|---:|---:|---:|'])
    for prefix, cell in rows:
        lines.append(prefix + ' | '.join(C.interval(cell['CE_minus_DP'][k]) for k in ('early', 'mixed', 'retention')) + ' |')
    records = [r[s][o] for r in panel['receipts'] for s, o in GRID]
    devices = ', '.join(sorted({r['DP']['device'] for r in records}))
    drift = max(r['DP']['max_final_drift'] for r in records)
    lines.extend(['', '### Additional training per fit', '',
                  '| Policy | Device | Mean updates | Mean selector linear MACs | Mean training seconds |',
                  '|---|---|---:|---:|---:|'])
    for arm, device, mac_field in [('CE', 'CPU', 'actual_mac'), ('DP', devices, 'target_mac')]:
        updates = np.mean([r[arm]['updates'] for r in records])
        seconds = np.mean([r[arm]['seconds'] for r in records])
        macs = np.mean([r['CE'][mac_field] for r in records])
        lines.append(f'| {arm} | {device} | {updates:,.1f} | {macs:,.0f} | {seconds:.2f} |')
    lines.extend(['', f'The largest final MSE change on CPU rescoring was {drift:.6g}.', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS / 'optimization_crossover_20261212')
    parser.add_argument('--stage', choices=C.READERS, default='cross')
    parser.add_argument('--variant', choices=(*C.VARIANTS, 'both'), default='both')
    parser.add_argument('--omit-rebuilt', action='store_true')
    parser.add_argument('--ce-only', action='store_true')
    args = parser.parse_args()
    variants = C.VARIANTS if args.variant == 'both' else [args.variant]
    name = f'{args.stage}_{args.variant}' + ('_omit' if args.omit_rebuilt else '')
    draws = np.random.default_rng(DRAW_SEED).integers(0, 32, (DRAWS, 32))
    panels = {v: panel(args, v, draws, args.ce_only) for v in variants}
    report = dict(job=os.getenv('SLURM_JOB_ID'), stage=args.stage, omit_rebuilt=args.omit_rebuilt,
                  families=C.FAMILIES[::3], world_models=C.READERS[args.stage], selectors=C.SEEDS,
                  draws=DRAWS, seed=DRAW_SEED, panels=panels)
    lines = ['# PushT · Does the starting selector or later feedback change the RL gain?', '',
             'Each row starts two copies of the same supervised selector (B0). One continues cross-entropy '
             'training (CE). The other optimizes expected prediction error by exact dynamic programming (DP). '
             'Both use the same frozen world model. Feedback is final-only or a 50/50 mix of final and early errors.', '',
             '**Primary outcome** is greedy final prediction MSE averaged over +6 and +12. Lower is better. '
             '**Positive CE − DP favors DP.** A positive B0 − DP also means DP improved on its own start. '
             'The cue fraction has the opposite direction, with higher retention indicating more cues kept.', '']
    if args.ce_only:
        name += '_ce'
        lines = ['# PushT · Continued supervision only', '',
                 'This control measures the effect of switching the feedback schedule on the same supervised '
                 'training pools, before comparing with RL. A positive mixed minus final-only difference '
                 'means higher error or greater cue retention with mixed feedback. The final error averages '
                 '+6 and +12, and mixed error gives equal weight to final and mean early error.', '']
    if 'v5c' in panels and 29 in C.READERS[args.stage]:
        if args.omit_rebuilt:
            lines.extend(['The distractor grid excludes world model 29 with selector 17 from every cell because '
                          'the original final-only checkpoint could not be reconstructed exactly.', ''])
        else:
            lines.extend(['**Distractor sensitivity analysis.** World model 29 and selector 17 use a rebuilt '
                          'final-only starting checkpoint shared by both objectives and both training rules. '
                          'The mixed starting checkpoint is original.', ''])
    for v, result in panels.items():
        (describe_ce if args.ce_only else describe)(lines, v, result)
    lines.extend(['## Reading the comparisons', '',
                  'Within a start, both CE objectives use the same sampled memory states, with targets recomputed '
                  'for each schedule. DP weights states by its own policy. A start effect can include changes in '
                  'the supervised state distribution. A feedback effect alone cannot establish a temporal trade-off. '
                  'Check early and final errors for opposing changes.', '',
                  'Selector linear multiply–accumulates after B0 match to the nearest supervised pool. Each interval '
                  'uses 20,000 paired resamples of 32 development families. Each family averages its three siblings '
                  'and every included seed pair. Intervals condition on the fitted seeds and are unadjusted for '
                  f'multiple comparisons. [Per-family and per-seed details]({name}.json)'])
    (args.out / f'{name}.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.out / f'{name}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
