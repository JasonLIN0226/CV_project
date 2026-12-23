"""Separate the final-checkpoint development lock from the one-shot paired test."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate.fetch_learned_inputs import check_hindsight_bound, make_inputs, original
from scripts.train_scorer import fetch_learned as fit

OUT, WORK, SEEDS = fit.OUT, fit.WORK, fit.SEEDS
NAMES = ['base'] + [s+'_'+a for s in ('warm','cold') for a in fit.ARMS]
LOCK = OUT/'lock.json'
DESIGN = '3831906da646ebd130834bd689ab2a982b464f47be1c03389ab72bc6f430fbb7'


def write_json(path, doc):
    with path.open('x') as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write('\n')


def manifests():
    files = original.manifest()
    extra = [OUT/'protocol.md', WORK/'costs.npz', OUT/'costs.json',
             Path('scripts/train_scorer/physical_policy.py'), Path(fit.__file__),
             Path('src/bounded_memory/methods/sampled_risk.py'),
             Path('scripts/aggregate_results/fetch_learned_costs.py')]
    extra.extend(Path('scripts/evaluate')/f'fetch_learned_{s}.py' for s in ('inputs','bank','score'))
    extra.extend((OUT/'fits').glob('*.json'))
    extra.extend((WORK/'fits').glob('*.pt'))
    files.update({str(p.resolve().relative_to(original.ROOT)):fit.digest(p) for p in extra})
    return files


def load_fits():
    meta = {}
    assert fit.digest(OUT/'protocol.md') == DESIGN
    costs = json.loads((OUT/'costs.json').read_text())
    assert fit.digest(WORK/'costs.npz') == costs['cost_sha'] == fit.COST_SHA
    assert fit.digest(fit.BASE/'pickup.npz') == costs['input_sha']
    for name in NAMES:
        meta[name] = []
        for seed in SEEDS:
            tag = f'{name}_{seed}'
            record = json.loads((OUT/'fits'/f'{tag}.json').read_text())
            assert record['name'] == name and record['source'] == fit.digest(fit.__file__)
            assert fit.digest(WORK/'fits'/f'{tag}.pt') == record['weights_sha256']
            stat = record['stats']
            assert stat['seed'] == seed and stat['final_sha256'] == fit.policy._digest(fit.load_model(name, seed))
            assert stat['epochs'] == (12 if name=='base' else 24)
            assert stat['updates'] == 18*stat['epochs']
            assert stat['scored_pools'] == 2304*stat['epochs']*(56 if name.endswith('sample4') else 560)
            assert stat['width'] == 48 and stat['features'] == 20 and stat['batch_size'] == 128
            meta[name].append(record)
    for i in range(3):
        init = meta['base'][i]['stats']
        orders = set()
        for name in NAMES[1:]:
            stats = meta[name][i]['stats']
            orders.add(stats['order_sha256'])
            assert stats['initial_sha256'] == init['final_sha256' if name.startswith('warm') else 'initial_sha256']
        assert len(orders) == 1
    return meta


def design(meta):
    summary = {}
    for name, runs in meta.items():
        cost = {}
        for k in ('seconds','linear_macs','scored_pools','updates'):
            vals = np.array([r['stats'][k] for r in runs])
            if name.startswith('warm'):
                vals += np.array([r['stats'][k] for r in meta['base']])
            cost[k] = float(vals.mean())
        summary[name] = dict(dev=float(np.mean([r['dev']['success'] for r in runs])), **cost)
    rivals = [n for n in NAMES if n=='base' or n.endswith(('_ce','_rank','_imitation','_brier'))]
    rival = min(rivals, key=lambda n:(-summary[n]['dev'],n))
    return dict(rival=rival, dev_and_training=summary, files=manifests(), seeds=list(SEEDS),
                primary=['warm_exact_regret','warm_exact_brier'], bootstrap_seed=190914, draws=20000)


def paired(a, b, counts):
    d = (a-b).reshape(64,128).mean(1)
    bounds = np.quantile(counts @ d/64, [.025,.975])
    return dict(delta=float(d.mean()), low=float(bounds[0]), high=float(bounds[1]),
                fixtures_won=int((d>0).sum()), fixtures_lost=int((d<0).sum()))


def test(lock):
    if (OUT/'results.json').exists() or (OUT/'actions.npz').exists():
        raise FileExistsError('Test already recorded')
    x,y,controls,checks = make_inputs(WORK/'bank.npz')
    assert checks['first_fixture'] == 82100 and checks['protocol_sha256'] == DESIGN
    with np.load(fit.BASE/'pickup.npz') as dev:
        c, t, p = dev['c'], dev['t'], dev['p']
    archive = dict(x=x,y=y)
    archive['dp_memory'] = original.gate.retain(x, dict(original.rules(t, p))['dp'])
    archive['dp_action'] = fit.forecast(archive['dp_memory'], t).argmax(1).astype(np.uint8)
    np.testing.assert_array_equal(y[np.arange(len(x)),archive['dp_action']],controls['dp'])
    score, stats = dict(controls), {}
    for name in NAMES:
        runs = []
        for seed in SEEDS:
            measures, memory = fit.evaluate(fit.load_model(name, seed), x, y, c, t)
            check_hindsight_bound(controls, measures['success'], name)
            np.testing.assert_array_equal(measures['regret'], controls['state']-measures['success'])
            tag = f'{name}_{seed}'
            archive[tag+'_action'] = measures['action'].astype(np.uint8)
            archive[tag+'_memory'] = memory
            runs.append({k:v for k,v in measures.items() if k!='action'})
        by_metric = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
        score[name] = by_metric['success'].mean(0)
        stats[name] = {k:float(vals.mean()) for k,vals in by_metric.items()}
        stats[name]['by_seed'] = by_metric['success'].mean(1).tolist()
        stats[name]['counts'] = by_metric['success'].sum(1).astype(int).tolist()
    for name, v in score.items():
        archive['fixture_'+name] = v.reshape(64,128).mean(1)
    draws = np.random.default_rng(lock['bootstrap_seed']).integers(64, size=(lock['draws'],64))
    counts = np.zeros(draws.shape, float)
    np.add.at(counts,(np.arange(len(counts))[:,None], draws),1)
    contrasts = {}
    for ours in ('warm_exact_regret','warm_sample4','warm_sample40','cold_exact_regret','dp'):
        contrasts[ours] = {}
        for other in score:
            if ours == other:
                continue
            result = paired(score[ours],score[other],counts)
            if ours in NAMES and other in NAMES:
                d = lock['dev_and_training']
                for key in ('linear_macs','seconds'):
                    result[key+'_ratio'] = d[ours][key]/d[other][key]
            contrasts[ours][other] = result
    with (OUT/'actions.npz').open('xb') as f:
        np.savez_compressed(f, **archive)
    receipt = WORK/'physical_receipt.json'
    with (OUT/'physical_receipt.json').open('xb') as f:
        f.write(receipt.read_bytes())
    result = dict(lock=fit.digest(LOCK), actions=fit.digest(OUT/'actions.npz'), checks=checks,
                  rival=lock['rival'], fits=stats, controls={k:float(v.mean()) for k,v in controls.items()},
                  paired=contrasts, finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/'results.json', result)
    print('Primary', contrasts['warm_exact_regret']['warm_exact_brier'])
    print('Rival', lock['rival'], contrasts['warm_sample4'][lock['rival']])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('step', choices=['lock','replay'])
    fit.configure()
    step = cli.parse_args().step
    inputs = design(load_fits())
    if step == 'lock':
        write_json(LOCK, dict(locked_utc=datetime.now(timezone.utc).isoformat(), **inputs))
        print(inputs['rival'],inputs['dev_and_training'])
    else:
        lock = json.loads(LOCK.read_text())
        if inputs != {k:v for k,v in lock.items() if k!='locked_utc'}:
            raise RuntimeError('Locked comparison changed')
        test(lock)
