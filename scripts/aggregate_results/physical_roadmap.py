"""Audit E3 gates and count common optimal actions on the two-station F1 branch tables."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def outcome_statistics(scores, families):
    per_family = scores.reshape(families, -1).mean(axis=1)
    indices = np.random.default_rng(12012).integers(0, families, (20000, families))
    draws = per_family[indices].mean(axis=1)
    return [float(per_family.mean()), *np.quantile(draws, [.025, .975]).tolist()]


def station_actions(work, manifest, plan, reference):
    seeds = manifest['dev']['seeds']
    if len(set(seeds)) != 32 or set(seeds) & set(manifest['train']['seeds']):
        raise ValueError('Unexpected development split')
    goals = np.asarray(plan['goals_degrees'])
    np.testing.assert_array_equal(goals, [-30, -15, 0, 15, 30])
    raw = []
    for seed in seeds:
        for sibling in range(6):
            with np.load(work / 'multi' / str(seed) / f'query-{sibling}.npz') as d:
                if int(d['factual']) != sibling:
                    raise ValueError('Unexpected sibling')
                raw.append(d['branches'])
    branches = np.stack(raw)
    if branches.shape != (192, 6, 16, 7) or not np.isfinite(branches).all():
        raise ValueError('Missing state or action')
    error = np.abs((branches[..., 3, None] - goals + 180) % 360 - 180)
    success = (error <= 4) & ~branches[..., 6, None].astype(bool)
    best = success.max(axis=2, keepdims=True)
    common = (success == best).all(axis=1).any(axis=1)
    gain = best.squeeze(2).mean(axis=1) - success.mean(axis=1).max(axis=1)
    np.testing.assert_array_equal(~common, gain > 1e-9)
    np.testing.assert_allclose(outcome_statistics(gain, 16), reference['intervention_gain'])
    factual = success[np.arange(192), np.arange(192) % 6]
    np.testing.assert_allclose(outcome_statistics(factual.max(axis=1), 16), reference['factual_ceiling'])
    return dict(no_common_optimum=outcome_statistics(~common, 16), no_common_count=int((~common).sum()),
                cases=int(common.size), by_goal=(~common).mean(axis=0).tolist(), degrees=goals.tolist(),
                dev_pairs=16, executed_queries=len(raw), hidden_states=6, candidates=16,
                table_sha256=hashlib.sha256(branches.tobytes()).hexdigest())


def gates(state, disjoint, scores):
    original = scores['open_loop']
    grouped = original['paired']
    measured = dict(state=state, history=grouped['full-recent'], recovery=original['recovery'],
                    separation=grouped['causal-minus-strongest'])
    np.testing.assert_allclose(measured['recovery'][0], grouped['causal-recent'][0] / measured['history'][0])
    thresholds = dict(state=.15, history=.15, recovery=.70, separation=.10)
    checks = {k: dict(value_ci95=v, threshold=thresholds[k], passed=v[0] >= thresholds[k])
              for k, v in measured.items()}
    return dict(gates=checks, eligible=all(v['passed'] for v in checks.values()),
                strongest=original['strongest'], ceiling_minus_strongest=grouped['ceiling-minus-strongest'],
                no_common_optimum=disjoint, history_with_feedback=scores['feedback']['paired']['full-recent'])


def main():
    work, source, target = map(Path, sys.argv[1:])
    hashes = {}

    def load(name):
        data = (source / (name + '.json')).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    v4, multi, stations = load('state'), load('multi_state'), load('stations_f1')
    station_check = station_actions(work, load('multi_families'), load('plan'), stations)
    audit, paired = load('audit'), load('verification')['intervals']
    panels = dict(v4=gates(v4['information_gain'], v4['no_common_optimum'], audit['v4']),
                  multi=gates(multi['gain'], multi['no_common'], audit['multi']),
                  stations=gates(stations['intervention_gain'], station_check['no_common_optimum'], paired))
    report = dict(job=os.environ['SLURM_JOB_ID'], source_sha256=hashes, panels=panels,
                  station_intersections=station_check, protocol='E3 + F1 development only',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with target.open('x') as f:
        f.write(payload)
    print(payload)


if __name__ == '__main__':
    main()
