"""Fit the preregistered timed-handoff selectors on training data only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.fetch_pairing_costs import BASE, decode, forecast, losses
from scripts.train_scorer import physical_policy as policy

OUT = Path('runs/fetch_learned_20261219')
WORK = Path('build/fetch_learned_20261219')
SEEDS = (17, 29, 43)
ARMS = ('exact_regret', 'exact_brier', 'ce', 'imitation', 'rank', 'sample4', 'sample40')
COST_SHA = 'f155bcf023fedc7fa4cfb3bf5bf47ba7dda4a87a9fd2f5dad269b8b513a2973f'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def deploy(model, x, lookup):
    """Only two uint8s persist. Expand the 3-token pool at each write."""
    memory = x[:, :2].copy()
    rows = np.arange(len(x))[:, None]
    for step in range(2, x.shape[1]):
        pool = np.column_stack((memory, x[:, step]))
        drop = model(lookup[pool.astype(np.int64)], step).argmax(-1).numpy()
        keep = np.arange(2)[None, :]
        memory = pool[rows, keep + (keep >= drop[:, None])]
    return memory


def evaluate(model, x, y, c, t):
    lookup = torch.from_numpy(decode(np.arange(256, dtype=np.uint8), c))
    tokens = deploy(model, x, lookup)
    ids = policy.greedy(model, torch.from_numpy(decode(x, c))).numpy()
    np.testing.assert_array_equal(tokens, np.take_along_axis(x, ids, 1))
    q = forecast(tokens, t)
    return losses(q, y, forecast(x, t)), tokens


def load_model(name, seed):
    model = policy.Policy(20, 48)
    model.load_state_dict(torch.load(WORK/'fits'/f'{name}_{seed}.pt', weights_only=True))
    return model.eval()


def run(seed):
    configure()
    for root in (WORK, OUT):
        (root/'fits').mkdir(parents=True, exist_ok=True)
    assert digest(WORK/'costs.npz') == COST_SHA
    with np.load(WORK/'costs.npz') as table, np.load(BASE/'pickup.npz') as data:
        for key, orig in [('x','xt'), ('t','t'), ('c','c')]:
            np.testing.assert_array_equal(table[key], data[orig])
        X = torch.from_numpy(decode(table['x'], table['c']))
        cost = {key: torch.from_numpy(table[key]) for key in ('regret','mse','rank','imitation')}
        dev = data['x'], data['y'][..., 0], data['c'], data['t']
    args = dict(seed=seed, width=48, lr=.002, weight_decay=.0001, clip=1.,
                batch_size=128, temperature=1., beta=.1)

    def train(name, initial=None):
        path = WORK/'fits'/f'{name}_{seed}.pt'
        report = OUT/'fits'/f'{name}_{seed}.json'
        if report.exists():
            info = json.loads(report.read_text())
            assert digest(path) == info['weights_sha256'] and info['source'] == digest(__file__)
            return policy.Run(load_model(name, seed), info['stats'])
        arm = name.split('_', 1)[1] if name != 'base' else 'ce'
        mode = 'sampled' if arm.startswith('sample') else arm if arm in ('ce','imitation') else 'exact'
        target = {'exact_brier':'mse', 'rank':'rank'}.get(arm, 'regret')
        paths = int(arm[6:]) if mode == 'sampled' else None
        print('Fitting', name, seed, flush=True)
        result = policy.fit(X, cost[target], mode=mode, initial=initial, paths=paths,
                            epochs=12 if name=='base' else 24,
                            imitation_cost=cost['imitation'] if mode=='imitation' else None, **args)
        measurements, _ = evaluate(result.policy, *dev)
        dev_means = {k:float(v.mean()) for k,v in measurements.items() if k!='action'}
        torch.save(result.policy.state_dict(), path)
        info = dict(name=name, stats=result.stats, dev=dev_means, source=digest(__file__),
                    weights_sha256=digest(path), persistent_bytes=2, cost_sha256=COST_SHA)
        with report.open('x') as f:
            json.dump(info, f, indent=2)
        print(name, seed, round(dev_means['success'], 5), round(result.stats['seconds'], 2), flush=True)
        return result

    base = train('base')
    for start in ('warm','cold'):
        for arm in ARMS:
            train(start + '_' + arm, base if start == 'warm' else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    run(parser.parse_args().seed)
