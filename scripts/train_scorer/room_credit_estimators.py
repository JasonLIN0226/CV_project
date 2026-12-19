"""One policy improvement on matched B0 prefixes, with exact and estimated action costs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as nnf

from scripts.train_scorer import room_feedback_density as F

D, H = F.D, F.H
TAU, K = .02, 4
PAIRS = ((0, 1), (0, 2), (1, 2))
ARMS = ('exact', 'sampled', 'critic', 'energy', 'exact_kl', 'exact_long', 'sampled_long')


def center(q):
    return q - q.mean(-1, keepdim=True)


def energy_target(logits, q):
    return (logits - center(q) / TAU).softmax(-1)


def exact(logits, branches, costs):
    ps = logits.softmax(-1).split([len(b) for b in branches], dim=1)
    future = 0.
    result = []
    for p, b, c in reversed(list(zip(ps, branches, costs))):
        q = (c + future)[:, b]
        future = (q * p).sum(-1)
        result.append(q)
    return result[::-1], future[:, 0]


def draw(logits, u):
    cdf = logits.softmax(-1).cumsum(-1)
    return (u[..., None] > cdf).sum(-1).clamp_max(2)


def prefixes(model, parts, branches, seed):
    n = len(parts[0])
    gen = torch.Generator().manual_seed(937 + seed)
    index = torch.zeros(n, dtype=torch.long)
    nodes, features, logits = [], [], []
    for chunk, b in zip(parts, branches):
        current = chunk[torch.arange(n), index]
        scores = model(current)
        logits.append(scores)
        nodes.append(index)
        features.append(current)
        index = b[index, draw(scores, torch.rand(n, generator=gen))]
    return nodes, torch.stack(features, 1), torch.stack(logits, 1)


def rollout(model, parts, branches, costs, nodes, seed, k=K):
    gen = torch.Generator().manual_seed(1753 + seed)
    n = len(nodes[0])
    rows = torch.arange(n)[:, None, None]
    labels = []
    for t, node in enumerate(nodes):
        index = branches[t][node, None, :].expand(n, k, 3)
        total = costs[t][rows, index]
        for j in range(t + 1, len(nodes)):
            x = parts[j][rows, index]
            logits = model(x.flatten(0, 2)).reshape(n, k, 3, 3)
            action = draw(logits, torch.rand(n, k, 1, generator=gen))
            index = branches[j][index, action]
            total += costs[j][rows, index]
        labels.append(total.mean(1))
    return torch.stack(labels, 1)


@torch.no_grad()
def label(model, x, branches, costs, seed):
    costs = [w*c for w, c in zip(F.weights('mixed'), costs)]
    parts = x.split([len(b) for b in branches], dim=1)
    n = len(x)
    t = time.perf_counter()
    nodes, features, old = prefixes(model, parts, branches, seed)
    start = time.perf_counter()
    all_logits = F.forward(model, x)
    q, value = exact(all_logits, branches, costs)
    truth = torch.stack([qt[torch.arange(n), s] for qt, s in zip(q, nodes)], 1)
    end = time.perf_counter()
    torch.testing.assert_close(value, D.risk(all_logits, branches, costs))
    torch.testing.assert_close((old[:, 0].softmax(-1)*truth[:, 0]).sum(-1), value)
    t2 = time.perf_counter()
    sample = rollout(model, parts, branches, costs, nodes, seed)
    finished = time.perf_counter()
    trace = dict(prefix_seconds=start-t, exact_seconds=end-start, sampled_seconds=finished-t2,
                 common_pools=n*F.N, exact_pools=n*x.shape[1],
                 sampled_pools=n*3*K*F.N*(F.N-1)//2, forced_actions=n*3*F.N,
                 continuations=n*3*F.N*K)
    return features, old, truth, sample, trace


def fit(model, x, targets, seed, mode, epochs=30):
    counts = dict(mac=0, pools=0, updates=0)

    def count(layer, inputs, outputs):
        n = outputs.numel() // layer.out_features
        counts['mac'] += n * layer.in_features * layer.out_features * (2 + int(inputs[0].requires_grad))
        if layer is model.phi[0]:
            counts['pools'] += n // 3
            counts['updates'] += 1

    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    start = time.perf_counter()
    trace = []
    for _ in range(epochs):
        total = 0.
        for ix in torch.randperm(len(x), generator=gen).split(64):
            logits = F.forward(model, x[ix])
            if mode == 'critic':
                loss = (center(logits) - center(targets[ix]) / TAU).square().mean()
            elif mode == 'risk':
                loss = (logits.softmax(-1) * center(targets[ix])).sum(-1).mean()
            elif mode == 'project':
                loss = -(logits.log_softmax(-1) * targets[ix]).sum(-1).mean()
            else:
                raise ValueError(mode)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(ix)
        trace.append(total/len(x))
    counts['seconds'] = time.perf_counter() - start
    for hook in hooks:
        hook.remove()
    if not np.isfinite(trace).all() or counts['pools'] != epochs*len(x)*x.shape[1]:
        raise ValueError(f'Invalid training {counts}')
    return counts, trace


def gaps(q):
    return torch.stack([q[..., i] - q[..., j] for i, j in PAIRS], dim=-1)


def errors(q, truth):
    gap, gold = gaps(q), gaps(truth)
    valid = gold.abs() > 1e-6
    ordering = ((gap * gold) > 0).float() + .5 * (gap == 0).float()
    return dict(relative_mae=(gap - gold).abs().mean((1, 2)), valid=valid.sum((1, 2)),
                correct=(valid * ordering).sum((1, 2)))


def survival(logits, branches):
    probabilities = logits.softmax(-1).split([len(b) for b in branches], dim=1)
    mass = logits.new_ones((len(logits), 1))
    for i, (p, b) in enumerate(zip(probabilities, branches)):
        size = (i+3)*(i+2)//2
        source = (mass[:, :, None] * p).flatten(1)
        mass = logits.new_zeros((len(p), size)).scatter_add(1, b.flatten().expand(len(p), -1), source)
    torch.testing.assert_close(mass.sum(1), torch.ones(len(mass)))
    pairs = torch.tril_indices(len(branches)+2, len(branches)+2, offset=-1)
    retained = ((pairs < 3).float().sum(0) * mass).sum(1)
    return retained / 2


@torch.no_grad()
def diagnostics(model, dev, features, target):
    _, _, _, b, x, costs = dev
    logits = F.forward(model, x)
    risk = F.clock_losses(logits, b, costs)
    values = dict(stochastic_mixed=risk @ F.weights('mixed'), stochastic_final=risk[:, -1],
                  survival=survival(logits, b))
    if target is not None:
        values['projection_kl'] = nnf.kl_div(F.forward(model, features).log_softmax(-1), target,
                                             reduction='none').sum(-1).mean(1)
    return {k: v.tolist() for k, v in values.items()}


def run(args):
    task, seed = F.TASKS[args.index // 3], H.SEEDS[args.index % 3]
    stem = f'{task}-{seed}'
    for folder in (args.out, args.save):
        folder.mkdir(parents=True, exist_ok=True)
    dest = args.out / f'{stem}.json'
    if dest.exists():
        raise FileExistsError(dest)
    reference = json.loads((args.out.parent / 'room_exact_dp_20261212' / f'{stem}.json').read_text())
    ckpt = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if digest != reference['checkpoint_sha256']:
        raise ValueError('Changed starting models')
    saved = torch.load(ckpt, map_location='cpu', weights_only=True)
    reader = H.SiteReader().eval()
    reader.load_state_dict(saved['reader'])
    reader.requires_grad_(False)
    rooms = F.load_rooms(args.work, task, reader)
    train, dev = [F.inputs(rooms, split) for split in ('train', 'val')]
    val, vals, f, branches, dev_x, dev_costs = dev
    goals = val['state'][np.arange(len(vals)), val['goal']]
    metadata = dict(room=val['room'], route=val['route'], mask=val['mask'], site=val['goal'],
                    goals=goals, reset=val['route'] % 2)
    for k, v in metadata.items():
        np.testing.assert_array_equal(v, reference[k])
    np.testing.assert_array_equal(np.sort(val['view'][:, :3] // 2, axis=1),
                                  np.tile(np.arange(3), (len(vals), 1)))
    np.testing.assert_array_equal(val['goal'].reshape(-1, 3), np.tile(np.arange(3), (len(dev_x), 1)))
    table = D.transitions(args.out.parent / 'room_feedback_20261211/deployment.json')
    initial = saved['selectors']['dense']
    old = D.selector(dev_x.shape[-1], seed, initial).eval()
    start, _ = F.evaluate(old, task, table, val, vals, f, goals)
    for k, v in start.items():
        np.testing.assert_allclose(v, reference['methods']['dense'][k], atol=1e-5, rtol=0.)
    print('Verified starting deployment', stem)
    b, x, costs = train[-3:]
    features, logits, truth, sampled, training = label(old, x, b, costs, seed)
    dev_features, dev_logits, dev_truth, dev_sampled, testing = label(old, dev_x, branches, dev_costs, seed+500)
    print('Training prices', training)
    critic = D.selector(x.shape[-1], seed)
    critic_compute, critic_curve = fit(critic, features, sampled, seed, 'critic')
    with torch.no_grad():
        estimated = center(F.forward(critic, features))*TAU
        dev_estimated = center(F.forward(critic, dev_features))*TAU
    predictions = dict(exact=truth, sampled=sampled, critic=estimated)
    tests = dict(exact=dev_truth, sampled=dev_sampled, critic=dev_estimated)
    estimates = {k: {m: a.tolist() for m, a in errors(v, dev_truth).items()} for k, v in tests.items()}
    results = {'B0': dict(greedy=start, **diagnostics(old, dev, dev_features, None))}
    fits, paths = {}, {}
    for arm in ARMS:
        source = {'energy': 'critic', 'exact_kl': 'exact'}.get(arm, arm.removesuffix('_long'))
        q = predictions[source]
        kl = arm in ('energy', 'exact_kl')
        target = energy_target(logits, q) if kl else q
        actor = D.selector(x.shape[-1], seed, initial)
        budget, curve = fit(actor, features, target, seed, 'project' if kl else 'risk',
                            60 if arm.endswith('_long') else 30)
        fits[arm] = actor.state_dict()
        values, paths[arm] = F.evaluate(actor, task, table, val, vals, f, goals)
        target_dev = energy_target(dev_logits, tests[source]) if kl else None
        diagnostics_ = diagnostics(actor, dev, dev_features, target_dev)
        results[arm] = dict(greedy=values, estimate=source, compute=budget, trace=curve, **diagnostics_)
        print(arm, budget, 'success', np.mean(values['success']), 'survival', np.mean(diagnostics_['survival']))
    archive = args.save / f'{stem}.pt'
    torch.save(dict(fits=fits, critic=critic.state_dict(), paths=paths, initial=initial,
                    truth=dev_truth, sampled=dev_sampled, estimated=dev_estimated), archive)
    info = dict(task=task, seed=seed, job=os.getenv('SLURM_JOB_ID'), cpu=torch.get_num_threads(),
                source_sha256=digest, saved_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                train_budget=training, dev_budget=testing, tau=TAU, rollouts=K,
                critic_compute=critic_compute, critic_curve=critic_curve, estimates=estimates,
                results=results, **{k: v.tolist() for k, v in metadata.items()})
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(info, allow_nan=False) + '\n')
    tmp.replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'out', 'save'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--index', type=int, choices=range(6), required=True)
    run(parser.parse_args())
