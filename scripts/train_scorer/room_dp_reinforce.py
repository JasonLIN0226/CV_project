"""Matched sampled policy gradients on the household development replay."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import room_exact_dp as D
from scripts.train_scorer import room_feedback as H
from scripts.train_scorer.room_feedback_reprice import score


def estimate(model, x, branches, prices, ix, samples, rng, forced=None):
    """One surrogate per history, with independent paths conditional on the history."""
    rows = ix[:, None].expand(-1, samples)
    state = torch.zeros_like(rows)
    offset = 0
    logs, losses = [], []
    for t, (branch, cost) in enumerate(zip(branches, prices)):
        inputs = x[rows, state + offset].flatten(0, 1)
        logp = model(inputs).log_softmax(-1)
        if forced is None:
            action = torch.multinomial(logp.detach().exp(), 1, generator=rng).reshape_as(rows)
        else:
            action = forced[:, :, t]
        logs.append(logp.gather(1, action.reshape(-1, 1)).reshape_as(rows))
        state = branch[state, action]
        losses.append(cost[rows, state])
        offset += len(branch)
    logp = torch.stack(logs, dim=2)
    returns = torch.stack(losses, dim=2).flip(2).cumsum(2).flip(2)
    baseline = (returns.sum(1, keepdim=True) - returns) / (samples - 1)
    surrogate = (logp * (returns - baseline).detach()).sum(2).mean(1)
    return surrogate, returns[:, :, 0], logp.detach()


def check_estimator(branches):
    """Exhaustively integrate the two-sample estimator for three decisions."""
    branches = branches[:3]
    rng = torch.Generator().manual_seed(9173)
    logits = torch.randn(1, sum(map(len, branches)), 3, dtype=torch.float64, generator=rng,
                         requires_grad=True)
    prices = [torch.rand(1, int(b.max()) + 1, generator=rng, dtype=torch.float64) for b in branches]
    actions = torch.cartesian_prod(*[torch.arange(3) for _ in range(6)]).reshape(-1, 2, 3)
    ix = torch.zeros(len(actions), dtype=torch.long)
    surrogate, losses, logs = estimate(lambda z: z.squeeze(-1), logits.unsqueeze(-1), branches,
                                        prices, ix, 2, None, actions)
    probability = logs.sum((1, 2)).exp()
    exact = D.risk(logits, branches, prices).sum()
    torch.testing.assert_close(probability.sum(), torch.ones_like(exact), atol=1e-12, rtol=0)
    torch.testing.assert_close(probability @ losses.mean(1), exact, atol=1e-12, rtol=0)
    sampled = torch.autograd.grad(probability @ surrogate, logits)[0]
    reference = torch.autograd.grad(exact, logits)[0]
    torch.testing.assert_close(sampled, reference, atol=1e-12, rtol=0)
    return float((sampled - reference).abs().max())


def train(model, x, branches, costs, seed, dense):
    start = time.perf_counter()
    prices = [c * (.5 / (len(costs) - 1) if dense else 0.) for c in costs[:-1]]
    prices.append(costs[-1] * (.5 if dense else 1.))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    shuffle = torch.Generator().manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed + 51000)
    curve, paths, steps = [], 0, 0
    for epoch in range(30):
        total = 0.
        for i, ix in enumerate(torch.randperm(len(x), generator=shuffle).split(64)):
            k = (18, 18, 19)[i % 3]
            surrogate, losses, _ = estimate(model, x, branches, prices, ix, k, sampler)
            opt.zero_grad()
            surrogate.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += losses.mean().item() * len(ix)
            paths += k * len(ix)
            steps += 1
        curve.append(total / len(x))
        if paths * len(branches) != (epoch + 1) * len(x) * sum(map(len, branches)):
            raise ValueError('Training pool count differs from exact DP')
        if epoch in (0, 9, 19, 29):
            print('epoch', epoch + 1, 'sampled training risk', curve[-1])
    return curve, dict(seconds=time.perf_counter() - start, sampled_paths=paths, updates=steps,
                       scored_pools=paths * len(branches), dp_pools=30 * len(x) * x.shape[1],
                       sampler_seed=seed + 51000, paths_per_minibatch_cycle=[18, 18, 19])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'out', 'save'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--index', type=int, choices=range(6), required=True)
    parser.add_argument('--start', choices=('fresh', 'warm'), default='fresh')
    args = parser.parse_args()
    task, seed = ('open', 'switch')[args.index // 3], H.SEEDS[args.index % 3]
    stem = f'{task}-{seed}'
    runs = args.out.parent.parent
    artifacts = args.save.parent.parent
    checkpoint = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    table = D.transitions(runs / 'room_feedback_20261211' / 'deployment.json')
    worlds = H.rooms(args.work, task)
    if set(worlds) != set(range(1, 17)) | set(range(21, 26)):
        raise ValueError(f'Room mismatch {list(worlds)}')
    reader = H.fit_reader(worlds, seed)
    reader.load_state_dict(weights['reader'])
    reader.eval()
    with torch.inference_mode():
        for w in worlds.values():
            w['read'] = reader(H.images(w['rgb'])).sigmoid().reshape(8, 6).numpy()
    db, val = [H.make_examples(worlds, split) for split in ('train', 'val')]
    features, fv = [H.frame_features(d, H.sensors(worlds, d)) for d in (db, val)]
    for i in (1, 2):
        np.testing.assert_array_equal(features[::3], features[i::3])
    branches, x = D.graph(features[::3])
    gradient_error = check_estimator(branches)
    print('Exact three-step estimator gradient check', gradient_error)
    goals = val['state'][np.arange(len(fv)), val['goal']]
    reset = val['route'] % 2
    meta = dict(room=val['room'], route=val['route'], mask=val['mask'], site=val['goal'],
                goals=goals, reset=reset)
    methods, controls, paths, fits, curves, compute = {}, {}, {}, {}, {}, {}

    def evaluate(model, values):
        path = H.roll(fv, np.random.default_rng(seed + 1), 'learned', model.eval())[1]
        p, final, early, hit = score(val, values, path)
        after = np.array([table[(task, rm, start, site, cmd)] for rm, start, site, cmd
                          in zip(val['room'], reset, val['goal'], (p >= .5).astype(int))])
        metrics = dict(p=p, final=final, early=early, hit=hit, success=after == goals,
                       mixed=.5 * (early + final))
        return torch.tensor(np.stack(path), dtype=torch.int16), metrics

    for calibrated in (False, True):
        directory = 'room_exact_dp_calibrated_20261212' if calibrated else 'room_exact_dp_20261212'
        source = json.loads((runs / directory / f'{stem}.json').read_text())
        archive = torch.load(artifacts / directory / f'{stem}.pt', map_location='cpu', weights_only=True)
        if source['checkpoint_sha256'] != digest:
            raise ValueError('Checkpoint mismatch')
        for name, array in meta.items():
            np.testing.assert_array_equal(array, source[name])
        key = 'cal' if calibrated else 'read'
        train_vals, val_vals = [H.sensors(worlds, d, key) for d in (db, val)]
        costs = [torch.from_numpy(c.reshape(-1, 3, c.shape[1]).mean(1)) for c in H.tables(db, train_vals)]
        for objective in ('terminal', 'dense'):
            control = ('repriced_' if calibrated else '') + f'{args.start}_{objective}'
            row = control + ('_cal' if calibrated else '')
            original = D.selector(x.shape[-1], seed, archive['fits'][control])
            replay, scored = evaluate(original, val_vals)
            torch.testing.assert_close(replay, archive['paths'][control], rtol=0, atol=0)
            errors = {k: float(np.max(np.abs(scored[k].astype(float) - expected)))
                      for k, expected in source['methods'][row].items()}
            if not all(e <= 1e-4 for e in errors.values()):
                raise ValueError(f'Control mismatch {row} {errors}')
            controls[row] = errors
            name = ('cal_' if calibrated else '') + f'reinforce_{objective}'
            print(task, seed, name, 'verified reference', row)
            start = weights['selectors'][objective] if args.start == 'warm' else None
            model = D.selector(x.shape[-1], seed, start)
            curves[name], compute[name] = train(model, x, branches, costs, seed, objective == 'dense')
            paths[name], metrics = evaluate(model, val_vals)
            fits[name] = model.state_dict()
            methods[name] = {k: a.tolist() for k, a in metrics.items()}
            print(name, {k: round(float(a.mean()), 5) for k, a in metrics.items()}, compute[name])

    result = dict(task=task, seed=seed, job=os.getenv('SLURM_JOB_ID'), checkpoint_sha256=digest,
                  control_max_errors=controls, gradient_max_error=gradient_error, compute=compute,
                  curves=curves, methods=methods, start=args.start, **{k: a.tolist() for k, a in meta.items()})
    args.save.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(paths=paths, fits=fits), args.save / f'{stem}.pt')
    dest = args.out / f'{stem}.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    temp.replace(dest)


if __name__ == '__main__':
    main()
