"""Direct expected-risk optimization for the two-view AI2-THOR development replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import room_feedback as H
from scripts.train_scorer.room_feedback_reprice import score


def graph(features):
    branches, inputs = [], []
    for clock in range(H.FIRST, H.T):
        arrival = clock - H.R
        pools = np.array([(i, j, arrival) for j in range(1, arrival) for i in range(j)])
        i, j, a = pools.T
        branches.append(torch.from_numpy(np.stack(
            (H.pair_idx(j, a), H.pair_idx(i, a), H.pair_idx(i, j)), axis=1)))
        rows = np.repeat(np.arange(len(features)), len(pools))
        x = H.policy_input(features, rows, np.full(len(rows), clock), np.tile(pools, (len(features), 1)))
        inputs.append(x.reshape(len(features), len(pools), 3, -1))
    return branches, torch.from_numpy(np.concatenate(inputs, axis=1))


def risk(logits, branches, prices):
    probabilities = logits.softmax(-1).split([len(b) for b in branches], dim=1)
    future = 0.
    for prob, branch, price in reversed(list(zip(probabilities, branches, prices))):
        future = (prob * (price + future)[:, branch]).sum(-1)
    return future[:, 0]


def check_tree(branches):
    gen = torch.Generator().manual_seed(107)
    logits = torch.randn(1, sum(map(len, branches)), 3, dtype=torch.float64, generator=gen,
                         requires_grad=True)
    prices = [torch.rand(1, int(b.max()) + 1, dtype=torch.float64, generator=gen) for b in branches]
    expected = risk(logits, branches, prices).sum()
    actions = torch.cartesian_prod(*[torch.arange(3) for _ in branches])
    p, total = 1., 0.
    mem = torch.tensor([0, 1]).expand(len(actions), 2)
    for k, prob in enumerate(logits[0].softmax(-1).split([len(b) for b in branches])):
        row = H.pair_idx(mem[:, 0], mem[:, 1])
        p = p * prob[row, actions[:, k]]
        pool = torch.column_stack((mem, torch.full_like(row, k + 2)))
        mem = pool[torch.arange(3)[None, :] != actions[:, k, None]].reshape(-1, 2)
        total = total + prices[k][0, H.pair_idx(mem[:, 0], mem[:, 1])]
    brute = (p * total).sum()
    torch.testing.assert_close(expected, brute, rtol=0., atol=1e-12)
    g, h = [torch.autograd.grad(v, logits)[0] for v in (expected, brute)]
    torch.testing.assert_close(g, h, rtol=0., atol=1e-12)
    print('Verified DP risk and gradients against', len(actions), 'paths')


def selector(width, seed, state=None):
    torch.manual_seed(seed)
    model = H.Scorer(hidden=48)
    model.phi[0] = torch.nn.Linear(width, 48)
    if state is not None:
        model.load_state_dict(state)
    return model


def train(model, x, branches, costs, seed, dense):
    prices = [c * (.5 / (len(costs)-1) if dense else 0.) for c in costs[:-1]]
    prices.append(costs[-1] * (.5 if dense else 1.))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    gen = torch.Generator().manual_seed(seed)
    curve = []
    for epoch in range(30):
        total = 0.
        for ix in torch.randperm(len(x), generator=gen).split(64):
            logits = model(x[ix].flatten(0, 1)).reshape(len(ix), -1, 3)
            loss = risk(logits, branches, [c[ix] for c in prices]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ix)
        curve.append(total / len(x))
        if epoch in (0, 9, 19, 29):
            print('epoch', epoch + 1, 'mean training risk', curve[-1])
    return curve


def transitions(path):
    table = {}
    for row in json.loads(path.read_text()):
        key = (row['task'], int(row['room'].removeprefix('FloorPlan')), row['reset'],
               row['target'], row['selected'])
        if not (row['visited'] and row['command_ok']) or table.setdefault(key, row['after']) != row['after']:
            raise ValueError(f'Unverified transition {key}')
    if len(table) != 120:
        raise ValueError(f'Expected 120 physical transitions, got {len(table)}')
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'out', 'save'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--index', type=int, choices=range(6), required=True)
    args = ap.parse_args()
    task, seed = ('open', 'switch')[args.index // 3], H.SEEDS[args.index % 3]
    previous = args.out.parent / 'room_feedback_20261211'
    baseline = json.loads((previous / f'{task}-{seed}.json').read_text())
    table = transitions(previous / 'deployment.json')
    checkpoint = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    worlds = H.rooms(args.work, task)
    if set(worlds) != set(range(1, 17)) | set(range(21, 26)):
        raise ValueError(f'Room mismatch {list(worlds)}')
    reader = H.SiteReader()
    reader.load_state_dict(weights['reader'])
    reader.eval()
    with torch.inference_mode():
        for world in worlds.values():
            world['read'] = reader(H.images(world['rgb'])).sigmoid().reshape(8, 6).numpy()
    db, val = [H.make_examples(worlds, split) for split in ('train', 'val')]
    v, vv = H.sensors(worlds, db), H.sensors(worlds, val)
    f, fv = H.frame_features(db, v), H.frame_features(val, vv)
    for i in (1, 2):
        np.testing.assert_array_equal(f[::3], f[i::3])
    branches, x = graph(f[::3])
    check_tree(branches)
    costs = [torch.from_numpy(c.reshape(-1, 3, c.shape[1]).mean(1)) for c in H.tables(db, v)]
    goals = val['state'][np.arange(len(vv)), val['goal']]
    reset = val['route'] % 2
    methods, controls, paths, fits, curves = {}, {}, {}, {}, {}

    def evaluate(name, model=None):
        mode = 'coverage' if model is None else 'learned'
        if model is not None:
            model.eval()
        path = H.roll(fv, np.random.default_rng(seed + 1), mode, model)[1]
        paths[name] = torch.tensor(np.stack(path), dtype=torch.int16)
        p, final, early, hit = score(val, vv, path)
        after = np.array([table[(task, rm, start, site, cmd)] for rm, start, site, cmd
                          in zip(val['room'], reset, val['goal'], (p >= .5).astype(int))])
        metrics = dict(p=p, final=final, early=early, hit=hit, success=after == goals,
                       mixed=.5 * (early + final))
        methods[name] = {k: a.tolist() for k, a in metrics.items()}
        print(name, {k: round(float(a.mean()), 5) for k, a in metrics.items()})
        if name in ('terminal', 'dense', 'own_terminal', 'own_dense', 'coverage'):
            original = sorted((r for r in baseline['rows'] if r['method'] == name), key=lambda r: r['episode'])
            controls[name] = {k: float(np.max(np.abs(metrics[k].astype(float) - [r[k] for r in original])))
                              for k in ('p', 'final', 'early', 'hit')}
            if max(controls[name].values()) > 1e-4:
                raise ValueError(f'{name} mismatch {controls[name]}')
            np.testing.assert_array_equal(metrics['success'], [r['correct'] for r in original])

    evaluate('coverage')
    for name in ('terminal', 'dense', 'own_terminal', 'own_dense'):
        evaluate(name, selector(x.shape[-1], seed, weights['selectors'][name]))
    for objective in ('terminal', 'dense'):
        for start in ('fresh', 'warm'):
            name = f'{start}_{objective}'
            print(task, seed, name)
            model = selector(x.shape[-1], seed, weights['selectors'][objective] if start == 'warm' else None)
            curves[name] = train(model, x, branches, costs, seed, objective == 'dense')
            evaluate(name, model)
            fits[name] = model.state_dict()
    result = dict(task=task, seed=seed, job=os.getenv('SLURM_JOB_ID'), control_max_errors=controls,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  room=val['room'].tolist(), route=val['route'].tolist(), mask=val['mask'].tolist(),
                  site=val['goal'].tolist(), goals=goals.tolist(), reset=reset.tolist(),
                  curves=curves, methods=methods)
    args.save.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(paths=paths, fits=fits), args.save / f'{task}-{seed}.pt')
    dest = args.out / f'{task}-{seed}.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    temp.replace(dest)


if __name__ == '__main__':
    main()
