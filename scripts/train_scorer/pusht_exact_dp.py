"""Optimize expected PushT forecast error through the current selector's entire decision tree."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import pusht_feedback as F

BATCH = 64
EPOCHS = 30
LR = 1e-3
DECAY = 1e-4


@lru_cache(None)
def geometry(t, device):
    a = t - F.P.R
    i, j = F.pairs(a, device)
    branch = torch.stack((F.pair_id(j, a), F.pair_id(i, a), F.pair_id(i, j)), -1)
    return i, j, torch.arange(a + 1, device=device), branch


def risk(model, d, costs, rows, dense):
    """V_6({0,1}) for each episode. The successor pair indexes the next clock's V."""
    q = d['q'][rows]
    future = 0.
    for t in sorted(costs, reverse=True):
        i, j, idx, branch = geometry(t, rows.device)
        x = F.features(d, rows, torch.full_like(rows, t), idx.expand(len(rows), -1))
        pi = F.all_logits(model, x, i, j).softmax(-1)
        weight = (q == t).float()
        if dense:
            weight = weight * torch.where(q > F.FIRST, .5, 1.) + (q > t) * .5 / (q - F.FIRST).clamp_min(1)
        post = costs[t][rows] * weight[:, None] + future
        future = (pi * post[:, branch]).sum(-1)
    return future[:, 0]


def tables(directory, data, device):
    costs = {}
    for t in range(F.FIRST, int(data['q'].max()) + 1):
        tab = torch.load(directory / 'costs' / f'{t}.pt', map_location='cpu', weights_only=True)
        expected = (len(data['q']), math.comb(t - F.P.R + 1, 2), len(F.P.HORIZONS))
        if tuple(tab.shape) != expected or not torch.isfinite(tab).all():
            raise ValueError(f'Invalid cost table at {t}')
        costs[t] = tab.mean(-1).to(device)
    return costs


def backward_graph(model, d, costs, sample, dense):
    """Capture only loss and backward. The optimizer updates parameters in place between replays."""
    rows = sample.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            risk(model, d, costs, rows, dense).mean().backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        loss = risk(model, d, costs, rows, dense).mean()
        loss.backward()

    def replay(batch):
        rows.copy_(batch)
        graph.replay()
        return loss

    return replay


def train(root, d, costs, rows, meta, dense, capture):
    name = 'dp_dense' if dense else 'dp_terminal'
    receipt = root / f'{name}.json'
    if receipt.exists() and (root / f'{name}.pt').exists():
        print('Already complete', name)
        return
    torch.manual_seed(meta['seed'])
    model = F.R.Scorer().to(rows.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    resume = root / f'{name}_progress.pt'
    history = []
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=True)
        if saved['meta'] != meta:
            raise ValueError('Mismatched training configuration')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        history = saved['epochs']
    start = time.monotonic()
    job = os.environ.get('SLURM_JOB_ID')
    print(name, 'starting after', len(history), 'epochs on', platform.node(), 'graph', capture)
    replay = backward_graph(model, d, costs, rows[:BATCH], dense) if capture else None
    for epoch in range(len(history), EPOCHS):
        generator = torch.Generator().manual_seed(meta['seed'] + 1000 * epoch)
        order = torch.randperm(len(rows), generator=generator).to(rows.device)
        total = torch.zeros((), device=rows.device)
        for batch in rows[order].split(BATCH):
            if replay is not None and len(batch) == BATCH:
                loss = replay(batch)
            else:
                opt.zero_grad(set_to_none=True)
                loss = risk(model, d, costs, batch, dense).mean()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.detach() * len(batch)
        value = total.item() / len(rows)
        if not math.isfinite(value):
            raise FloatingPointError(f'{name} nonfinite training risk')
        entry = dict(epoch=epoch + 1, risk=value, seconds=round(time.monotonic() - start, 2),
                     job=job, host=platform.node(), graph=capture, torch=str(torch.__version__))
        history.append(entry)
        F.atomic_save(dict(meta=meta, epochs=history, model=model.state_dict(), optimizer=opt.state_dict()), resume)
        print(name, entry, flush=True)
    F.atomic_save(model.cpu().state_dict(), root / f'{name}.pt')
    tmp = receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(**meta, method=name, history=history, complete=True), indent=2) + '\n')
    tmp.replace(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'work', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--version', required=True, choices=F.VERSIONS)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--arm', choices=['terminal', 'dense', 'both'], default='both')
    parser.add_argument('--eager', action='store_true')
    args = parser.parse_args()
    directory, data, d, _, _, archive = F.get_data(args)
    root = directory / 'exact_all_clocks'
    root.mkdir(exist_ok=True)
    digest = hashlib.sha256((archive / 'predictors' / f'seed_{args.seed}.pt').read_bytes()).hexdigest()
    if str(data['predictor_sha256']) != digest:
        raise ValueError('Predictor has changed since the cost tables were built')
    ids = np.flatnonzero(data['split'] == 'train')
    q = data['q'][ids]
    val = np.flatnonzero(data['split'] == 'validation')
    if len(ids) != 2880 or len(val) != 96 or np.intersect1d(data['family'][ids], data['family'][val]).size:
        raise ValueError('Unexpected episode split')
    device = d['q'].device
    rows = torch.as_tensor(ids, device=device)
    counts = {str(t): int((q >= t).sum()) for t in range(F.FIRST, int(q.max()) + 1)}
    states = sum(n * math.comb(int(t) - F.P.R, 2) for t, n in counts.items())
    meta = dict(seed=args.seed, version=args.version, predictor_sha256=digest, train_episodes=len(ids),
                train_families=len(np.unique(data['family'][ids])), epochs=EPOCHS, batch=BATCH,
                lr=LR, weight_decay=DECAY, decisions=sum(counts.values()), counts_by_clock=counts,
                reachable_states=states, action_values=3 * states, first=F.FIRST)
    print('Training', meta, flush=True)
    costs = tables(directory, data, device)
    for arm in ('terminal', 'dense'):
        if args.arm not in ('both', arm):
            continue
        with (root / f'dp_{arm}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(root, d, costs, rows, meta, arm == 'dense',
                  device.type == 'cuda' and not args.eager and len(rows) % BATCH == 0)


if __name__ == '__main__':
    main()
