"""Pair final-only and per-step training on matched PushT families."""
import json
import math

import numpy as np

from scripts.aggregate_results.feedback_experiments import NBOOT, ROOT, SEEDS, paired

OUT = ROOT / 'runs/pusht_exact_dp_all_clocks'
OLD = ROOT / 'runs/pusht_feedback_20261211'
REF = ROOT / 'runs/matched_targets_20261210/pusht'
OLD_METHODS = ('terminal', 'dense', 'own_terminal', 'own_dense', 'released', 'recent', 'marker', 'best_pair')
NEW_METHODS = ('dp_terminal', 'dp_dense', 'one_terminal', 'one_dense')


def read(path):
    return json.loads(path.read_text())


def check_training(records, old):
    groups = [records['one']['training'], *records['dp']['training'].values()]
    counts = groups[0]['counts_by_clock']
    n = sum(counts.values())
    states = sum(c * math.comb(int(t) - 4, 2) for t, c in counts.items())
    forecasts = sum(c * math.comb(int(t) - 3, 2) for t, c in counts.items())
    if forecasts != old['table_forecasts_train'] or n < 2880 or counts['6'] != 2880:
        raise ValueError('Training clock counts disagree with the forecast cache')
    for group in groups:
        if (group['train_episodes'] != 2880 or group['decisions'] != n or group['epochs'] != 30
                or not group['complete'] or group['counts_by_clock'] != counts):
            raise ValueError('Incomplete or unmatched training')
    for name, arm in records['dp']['training'].items():
        if (arm['predictor_sha256'] != records['dp']['predictor_sha256'] or arm['method'] != name
                or arm['reachable_states'] != states or arm['action_values'] != 3 * states
                or arm['train_families'] != 960 or arm['seed'] != old['seed']
                or arm['version'] != old['version'] or arm['batch'] != 64
                or [r['epoch'] for r in arm['history']] != list(range(1, 31))
                or not np.all(np.isfinite([r['risk'] for r in arm['history']]))):
            raise ValueError('Exact DP receipt mismatch')
    return dict(episode_decisions=n, reachable_states=states, actions=3 * states, pair_forecasts=forecasts)


def measurements(m, clocks):
    final = np.array(m['final'])
    early = np.array(m['early'])
    length = np.array(clocks) - 6
    if final.shape != (96, 2) or early.shape != final.shape:
        raise ValueError('Bad evaluation dimensions')
    hit = np.array(m['markers_kept'])
    metrics = dict(final=final.mean(1), early=early.mean(1), h6=final[:, 0], h12=final[:, 1],
                   mixed=np.where(length > 0, (final + early).mean(1) / 2, final.mean(1)),
                   all_clocks=(final.mean(1) + length * early.mean(1)) / (1 + length),
                   marker_hit=hit > 0, two_markers=hit == 2, identify=np.mean(m['sibling_correct'], 1))
    if 'soft_final' in m:
        if m['decisions_checked'] != sum(length + 1):
            raise ValueError('Missing clock')
        for i, seq in enumerate(m['per_clock']):
            if len(seq) != length[i] + 1:
                raise ValueError('Clock count mismatch')
            np.testing.assert_allclose(final[i], seq[-1], atol=1e-7)
            if length[i] > 0:
                np.testing.assert_allclose(early[i], np.mean(seq[:-1], 0), atol=1e-7)
        metrics.update(soft_final=np.array(m['soft_final']), soft_early=np.array(m['soft_early']),
                       soft_mixed=np.array(m['soft_dense']))
        soft = np.where(length > 0, (metrics['soft_final'] + metrics['soft_early']) / 2, metrics['soft_final'])
        np.testing.assert_allclose(metrics['soft_mixed'], soft, atol=1e-6)
    if not np.all(np.isfinite(list(metrics.values()))):
        raise ValueError('Nonfinite metrics')
    return metrics


def aggregate(version):
    per_seed, raw, checks, survival = {}, {}, [], {}
    reference = read(OLD / version / 'seed_17/results.json')
    family = np.array(reference['family'])
    if len(set(family)) != 32 or not np.all(np.unique(family, return_counts=True)[1] == 3):
        raise ValueError('Unexpected validation families')
    for seed in SEEDS:
        sub = f'{version}/seed_{seed}'
        old = read(OLD / sub / 'results.json')
        predictor = read(REF / sub / 'controls.json')['predictor_sha256']
        groups = {name: read(OUT / sub / f'{name}.json') for name in ('one', 'dp')}
        analysis = read(OUT / sub / 'dp_survival.json')
        survival[seed] = {}
        for arm in ('dp_terminal', 'dp_dense'):
            stats = analysis[arm]['train']
            if stats['n'] != old['train_episodes'] or abs(stats['protected']['probability'] - 1) > 2e-5:
                raise ValueError('Unexpected number of training episodes or failed protection')
            survival[seed][arm] = stats
        for entry in (old, *groups.values()):
            if (entry['seed'] != seed or entry['version'] != version
                    or any(entry[k] != reference[k] for k in ('family', 'ids', 'clocks'))):
                raise ValueError('Unpaired validation episodes')
        for entry in groups.values():
            if entry['predictor_sha256'] != predictor or list(entry['horizons']) != [6, 12]:
                raise ValueError('Prediction setup changed')
        checks.append(check_training(groups, old))
        methods = {**old['methods'], **groups['one']['methods'], **groups['dp']['methods']}
        per_seed[seed] = {}
        for name in OLD_METHODS + NEW_METHODS:
            metrics = measurements(methods[name], old['clocks'])
            per_seed[seed][name] = {k: float(np.mean(v)) for k, v in metrics.items()}
            for k, v in metrics.items():
                raw.setdefault(name, {}).setdefault(k, []).append(v)
    if not all(c == checks[0] for c in checks):
        raise ValueError('Seed coverage mismatch')
    means = {name: {k: np.mean(v, 0) for k, v in metrics.items()} for name, metrics in raw.items()}
    overall = {name: {k: float(v.mean()) for k, v in metrics.items()} for name, metrics in means.items()}
    contrasts = [('dp_dense', 'dp_terminal'), ('one_dense', 'one_terminal'),
                 ('dense', 'terminal'), ('own_dense', 'own_terminal')]
    for arm in ('terminal', 'dense'):
        contrasts += [('dp_' + arm, arm), ('dp_' + arm, 'one_' + arm),
                      ('one_' + arm, 'own_' + arm), ('dp_' + arm, 'own_' + arm)]
    changes = {f'{a} minus {b}': {k: paired(family, means[a][k], means[b][k])
                                 for k in means[a] if k in means[b]} for a, b in contrasts}
    a, b = raw['dp_dense'], raw['dp_terminal']
    hit_a, hit_b = (np.asarray(z['marker_hit']) for z in (a, b))
    diff = np.subtract(a['final'], b['final'])
    cue = {}
    for key, mask in [('both', hit_a & hit_b), ('neither', ~hit_a & ~hit_b),
                      ('only_terminal', hit_b & ~hit_a), ('only_dense', hit_a & ~hit_b)]:
        cue[key] = dict(seed_episodes=int(mask.sum()), delta_final=float(diff[mask].mean()) if mask.any() else None)
    return dict(coverage_per_seed_per_epoch=checks[0], means=overall, differences=changes,
                cue_subgroups=cue, by_seed=per_seed, train_survival=survival)


def main():
    result = {version: aggregate(version) for version in ('v5c', 'v5b')}
    result['inference'] = dict(resamples=NBOOT, unit='family', seeds=SEEDS, interval='paired 95% percentile')
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for version in ('v5c', 'v5b'):
        r = result[version]
        print(version, r['coverage_per_seed_per_epoch'])
        for name in NEW_METHODS:
            print(name, {k: round(v, 5) for k, v in r['means'][name].items()})
        print('dense - terminal', r['differences']['dp_dense minus dp_terminal'])
        print(r['cue_subgroups'])


if __name__ == '__main__':
    main()
