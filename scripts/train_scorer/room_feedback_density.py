"""D1 query weighting and D2 unbiased query sampling with exact deletion credit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from scripts.train_scorer import room_exact_dp as D
from scripts.train_scorer import room_feedback as H
from scripts.train_scorer.room_feedback_reprice import score
from scripts.train_scorer.room_supervised_continue import measured

TRAIN, DEV = tuple(range(1, 17)), tuple(range(21, 26))
TASKS = ('open', 'switch')
N = H.T - H.FIRST
SAMPLED = (1, 4, 16)
ARMS = ('terminal', 'uniform', 'event', 'mixed', 'k1', 'k4', 'k16')
CHECKPOINTS = (0, 1, 5, 10, 15, 20, 25, 30)


def weights(arm):
    w = torch.zeros(N)
    if arm == 'terminal':
        w[-1] = 1.
    elif arm == 'uniform':
        w.fill_(1. / N)
    elif arm == 'event':
        w[10 - H.FIRST] = w[-1] = .5
    elif arm in ('mixed', 'k1', 'k4', 'k16'):
        w[:-1] = .5 / (N - 1)
        w[-1] = .5
    else:
        raise ValueError(arm)
    return w


def sample(w, proposal, batch, k, generator):
    if (k not in SAMPLED or not torch.isclose(proposal.sum(), proposal.new_tensor(1.))
            or (proposal < 0).any() or ((w > 0) & (proposal == 0)).any()):
        raise ValueError('Unsupported query count or incomplete proposal')
    draws = torch.multinomial(proposal.expand(batch, -1), max(SAMPLED), replacement=True,
                              generator=generator)[:, :k]
    values = w[draws] / (proposal[draws] * k)
    return w.new_zeros((batch, len(w))).scatter_add_(1, draws, values)


def prices(costs, ix, w):
    return [c[ix] * weight for c, weight in zip(costs, w.split(1, dim=-1))]


def clock_losses(logits, branches, costs):
    """Exact expected loss at each query, including all prefix decisions."""
    p = logits.softmax(-1).split([len(b) for b in branches], dim=1)
    mass = logits.new_ones((len(logits), 1))
    result = []
    for prob, branch, cost in zip(p, branches, costs):
        source = (mass[:, :, None] * prob).flatten(1)
        mass = torch.zeros_like(cost).scatter_add(1, branch.flatten().expand(len(prob), -1), source)
        result.append((mass * cost).sum(1))
    return torch.stack(result, dim=1)


def forward(model, x):
    return model(x.flatten(0, 1)).reshape(len(x), -1, 3)


def grad(v, model):
    return torch.cat([g.flatten() for g in torch.autograd.grad(v, tuple(model.parameters()),
                                                               retain_graph=True)])


def noise(state, seed, x, branches, costs, ix):
    model = D.selector(x.shape[-1], seed, state)
    w = weights('mixed')
    trace = 0.
    reference = 0.
    for row in ix:
        losses = clock_losses(forward(model, x[row:row+1]), branches,
                              [c[row:row+1] for c in costs])[0]
        gradients = torch.stack([grad(loss, model).double() for loss in losses])
        mean = w.double() @ gradients
        trace += (w.double() @ (gradients - mean).square().sum(-1)).item()
        reference = reference + mean / len(ix)
    trace /= len(ix)**2
    logits = forward(model, x[ix])
    full = grad(D.risk(logits, branches, prices(costs, ix, w)).mean(), model)
    torch.testing.assert_close(reference, full.double(), atol=1e-6, rtol=1e-4)
    by_k = {}
    for k in SAMPLED:
        rng = torch.Generator().manual_seed(seed + 98271)
        errors = []
        for _ in range(32):
            sampled = sample(w, w, len(ix), k, rng)
            g = grad(D.risk(logits, branches, prices(costs, ix, sampled)).mean(), model)
            errors.append((g - full).double().square().sum().item())
        by_k[f'k{k}'] = dict(trace=trace / k, empirical_mse=float(np.mean(errors)))
    by_k['mixed'] = dict(trace=0., empirical_mse=0.)
    return dict(norm_squared=full.double().square().sum().item(), by_k=by_k)


def fit(model, x, branches, costs, seed, arm, snapshots, counts):
    w = weights(arm)
    k = int(arm[1:]) if arm.startswith('k') else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    order = torch.Generator().manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 78187)
    history = []
    for epoch in range(1, 31):
        total = 0.
        for ix in torch.randperm(len(x), generator=order).split(64):
            sampled = sample(w, w, len(ix), k, rng) if k else w
            counts += (sampled.expand(len(ix), -1) > 0).sum(0)
            logits = forward(model, x[ix])
            loss = D.risk(logits, branches, prices(costs, ix, sampled)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(ix)
        if epoch in CHECKPOINTS:
            snapshots[epoch] = {k: v.clone() for k, v in model.state_dict().items()}
        history.append(total / len(x))
    return history


def load_rooms(work, task, reader):
    rooms = {}
    for i in sorted(TRAIN + DEV, key=lambda i: f'FloorPlan{i}.npz'):
        with np.load(work / task / f'FloorPlan{i}.npz', allow_pickle=False) as data:
            rooms[i] = {key: data[key] for key in ('rgb', 'after', 'probes', 'transit')}
        with torch.inference_mode():
            rooms[i]['read'] = reader(H.images(rooms[i]['rgb'])).sigmoid().reshape(8, 6).numpy()
    return rooms


def inputs(rooms, split):
    db = H.make_examples(rooms, split)
    v = H.sensors(rooms, db)
    f = H.frame_features(db, v)
    expected = TRAIN if split == 'train' else DEV
    if (set(db['room']) != set(expected) or len(f) != len(expected)*144
            or not (db['view'][:, :10] >= 0).all() or not (db['view'][:, 10:] == -1).all()):
        raise ValueError('Unexpected room, split or shuffle timing')
    for i in (1, 2):
        np.testing.assert_array_equal(f[::3], f[i::3])
    branches, x = D.graph(f[::3])
    costs = [torch.from_numpy(c.reshape(-1, 3, c.shape[1]).mean(1)) for c in H.tables(db, v)]
    if len(costs) != N or any(not torch.isfinite(c).all() for c in costs):
        raise ValueError('Incomplete forecast table')
    return db, v, f, branches, x, costs


def evaluate(model, task, table, val, vals, f, goals):
    path = H.roll(f, np.random.default_rng(1), 'learned', model.eval())[1]
    p, last, early, hit = score(val, vals, path)
    after = np.array([table[(task, rm, route % 2, site, cmd)] for rm, route, site, cmd
                      in zip(val['room'], val['route'], val['goal'], (p >= .5).astype(int))])
    data = dict(p=p, final=last, early=early, hit=hit, success=after == goals)
    return {k: a.tolist() for k, a in data.items()}, torch.tensor(np.stack(path), dtype=torch.int16)


@torch.no_grad()
def validate(seed, snapshots, x, branches, costs):
    result = {}
    for epoch, state in snapshots.items():
        probe = D.selector(x.shape[-1], seed, state)
        logits = forward(probe, x)
        curve = clock_losses(logits, branches, costs).mean(0)
        expected = D.risk(logits, branches, [c * w for c, w in zip(costs, weights('mixed'))]).mean()
        torch.testing.assert_close(expected, curve @ weights('mixed'))
        result[epoch] = dict(mixed=expected.item(), final=curve[-1].item(), clocks=curve.tolist())
    return result


def run(args):
    task, seed = TASKS[args.index // 3], H.SEEDS[args.index % 3]
    name = f'{task}-{seed}'
    args.save.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f'{name}.json'
    if dest.exists():
        raise FileExistsError(dest)
    old = args.out.parent / 'room_exact_dp_20261212' / f'{name}.json'
    reference = json.loads(old.read_text())
    ckpt = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if digest != reference['checkpoint_sha256']:
        raise ValueError('Different frozen reader')
    saved = torch.load(ckpt, map_location='cpu', weights_only=True)
    reader = H.SiteReader().eval()
    reader.load_state_dict(saved['reader'])
    reader.requires_grad_(False)
    start = time.monotonic()
    rooms = load_rooms(args.work, task, reader)
    db, _, _, branches, x, costs = inputs(rooms, 'train')
    val, vals, f, dev_branches, dev_x, dev_costs = inputs(rooms, 'val')
    setup_seconds = time.monotonic() - start
    goals = val['state'][np.arange(len(vals)), val['goal']]
    metadata = dict(room=val['room'], route=val['route'], mask=val['mask'], site=val['goal'],
                    goals=goals, reset=val['route'] % 2)
    for field, values in metadata.items():
        np.testing.assert_array_equal(values, reference[field])
    table = D.transitions(args.out.parent / 'room_feedback_20261211/deployment.json')
    controls, results, fits, paths, audits = {}, {}, {}, {}, {}
    probe = D.selector(x.shape[-1], seed, saved['selectors']['terminal'])
    control, _ = evaluate(probe, task, table, val, vals, f, goals)
    for key, values in control.items():
        np.testing.assert_allclose(values, reference['methods']['terminal'][key], atol=1e-5, rtol=0.)
    print('Verified frozen RGB reader, deployment requests and control', name)
    audit_rng = np.random.default_rng(871)
    ix = torch.as_tensor(np.concatenate([
        audit_rng.choice(np.flatnonzero(db['room'][::3] == room), 4, replace=False) for room in TRAIN]))
    if len(ix) != 64:
        raise ValueError('Unexpected diagnostic batch')
    initial = D.selector(x.shape[-1], seed).state_dict()
    for arm in ARMS:
        model = D.selector(x.shape[-1], seed)
        for key, v in model.state_dict().items():
            torch.testing.assert_close(v, initial[key], rtol=0., atol=0.)
        snapshots = {0: initial}
        counts = torch.zeros(N, dtype=torch.long)
        budget, curve = measured(model, fit, x, branches, costs, seed, arm, snapshots, counts)
        budget.update(distinct_by_clock=counts.tolist(), queries=int(counts.sum()),
                      draws=int(arm[1:])*len(x)*30 if arm.startswith('k') else int(counts.sum()))
        diagnostics = validate(seed, snapshots, dev_x, dev_branches, dev_costs)
        values, paths[arm] = evaluate(model, task, table, val, vals, f, goals)
        fits[arm] = model.state_dict()
        if arm in ('terminal', 'mixed'):
            original = reference['methods']['fresh_' + ('dense' if arm == 'mixed' else arm)]
            controls[arm] = {k: float(np.max(np.abs(np.asarray(values[k], dtype=float) - original[k])))
                             for k in ('p', 'hit', 'success', 'final', 'early')}
        results[arm] = dict(compute=budget, curve=curve, stochastic=diagnostics, greedy=values,
                            target=weights(arm).tolist())
        print(arm, budget, 'success', np.mean(values['success']), 'final', np.mean(values['final']))
        if arm == 'mixed':
            for epoch in (0, 10, 30):
                audits[epoch] = noise(snapshots[epoch], seed, x, branches, costs, ix)
                print('Variance audit', epoch, audits[epoch])
    if len({v['compute']['mac'] for v in results.values()}) != 1:
        raise ValueError('Unmatched model compute')
    receipt = dict(task=task, seed=seed, job=os.getenv('SLURM_JOB_ID'), checkpoint_sha256=digest,
                   setup_seconds=setup_seconds, rgb_forwards=len(rooms), rgb_views=len(rooms)*48,
                   table_query_pairs=sum(c.shape[1] for c in costs)*len(db['room']),
                   source_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
                   host=platform.node(), torch=str(torch.__version__), cpus=torch.get_num_threads(),
                   diagnostic_rows=ix.tolist(), controls=controls, results=results, noise=audits,
                   **{k: v.tolist() for k, v in metadata.items()})
    checkpoint = args.save / f'{name}.pt'
    torch.save(dict(fits=fits, initial=initial, paths=paths), checkpoint)
    receipt['saved_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(receipt, allow_nan=False) + '\n')
    tmp.replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('work', 'out', 'save'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--index', type=int, choices=range(6), required=True)
    run(parser.parse_args())
