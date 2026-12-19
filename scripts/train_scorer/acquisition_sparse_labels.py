"""Generate two-slot PushT B0 labels for supplied training pools, without pair tables."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.train_scorer import acquisition_sparse_run as R

A, X, F = R.A, R.X, R.F


@dataclass(frozen=True)
class Labels:
    costs: torch.Tensor
    probabilities: torch.Tensor
    counts: dict[str, int]


def suffix_schedule(row, clock, pair, stop, mixed):
    """Group identical survivors and create descending ragged query ranges."""
    key, inverse = torch.unique(torch.cat((row[:, None], pair), dim=1), dim=0, return_inverse=True)
    end = stop[key[:, 0]]
    first = end.clone()
    if mixed:
        first.scatter_reduce_(0, inverse, clock, reduce='amin', include_self=True)
    lengths = end-first+1
    start = lengths.cumsum(0)-lengths
    group = torch.arange(len(key), device=row.device).repeat_interleave(lengths)
    offset = torch.arange(len(group), device=row.device)-start[group]
    time = end[group]-offset
    position = start[inverse]
    if mixed:
        position = position + end[inverse] - clock
    return key[group], time, start, lengths, position


def accumulate(values, start, lengths):
    """Add one later value at a time in the same order as X.held_costs."""
    order = lengths.argsort(descending=True)
    sizes = torch.bincount(lengths).flip(0).cumsum(0).flip(0)
    for k, n in enumerate(sizes[2:].tolist(), 1):
        index = start[order[:n]] + k
        values[index] += values[index-1]
    return values


class FixedSurvivors:
    """Label any valid (episode, decision, old, newer, incoming) states from W.sample.

    d is the sanitized training package including its original terminal targets.
    y contains observed targets at every clock. The frozen world model is shared.
    All copies of a sampled pool remain in the output in their original order.
    """

    def __init__(self, d, y, basis, base, adapter, *, row_batch=16, chunk=8192):
        if set(d) != A.TRAIN_KEYS or set(y) != {'y', 'squared'}:
            raise ValueError('Expected sanitized training inputs and observed query targets')
        if row_batch < 1 or chunk < 1:
            raise ValueError('Batch and chunk sizes must be positive')
        if any(m.training or any(p.requires_grad for p in m.parameters()) for m in (base, adapter)):
            raise ValueError('Freeze the world model and switch to evaluation mode first')
        self.d, self.y, self.b = d, y, basis
        self.base, self.adapter = base, adapter
        self.row_batch, self.chunk = row_batch, chunk

    def _forecast(self, key, time, counts):
        width = self.d['p'].size(1)
        address, inverse = torch.unique(key[:, 0]*width+time, return_inverse=True)
        view = A.context(self.d, address//width, address % width)
        recent = torch.cat([self.base(x) for x in view.split(self.chunk)])
        counts['base_calls'] += len(view)
        counts['base_batches'] += (len(view)+self.chunk-1)//self.chunk
        parts = []
        for part, t, ix in zip(key.split(self.chunk), time.split(self.chunk), inverse.split(self.chunk)):
            r, pair = part[:, 0], part[:, 1:]
            mask = torch.ones_like(pair, dtype=torch.bool)
            mem = A.slots(self.d, r, t, pair, mask)
            coeff = recent[ix]+self.adapter(view[ix], mem, mask)
            final = self.d['q'][r] == t
            target = torch.where(final[:, None, None], self.d['y'][r], self.y['y'][r, t])
            norm = torch.where(final[:, None], self.d['squared'][r], self.y['squared'][r, t])
            parts.append(A.mse(coeff, target, norm, self.b).mean(-1))
        counts['forecasts'] += len(time)
        counts['adapter_batches'] += len(parts)
        return torch.cat(parts)

    @torch.no_grad()
    def __call__(self, states, *, mixed):
        q = self.d['q']
        states = torch.as_tensor(states, device=q.device)
        if states.dtype != torch.long or states.ndim != 2 or states.shape[1] != 5 or not len(states):
            raise ValueError('Expected nonempty [N,5] int64 training states')
        r, t, i, j, a = states.T
        if not ((r >= 0) & (r < len(q))).all() or not (
                (i >= 0) & (i < j) & (j < a) & (a == t-A.R) & (t <= q[r])).all():
            raise ValueError('Illegal survivor pool or decision clock')
        counts = dict(pools=len(states), naive_forecasts=3*int((q[r]-t+1).sum()) if mixed else 3*len(states),
                      unique_pairs=0, forecasts=0, base_calls=0, adapter_batches=0, base_batches=0)
        costs = self.d['p'].new_empty(len(states), 3)
        rows, order = torch.sort(r)
        sizes = torch.unique_consecutive(rows, return_counts=True)[1]
        batches = [int(x.sum()) for x in sizes.cpu().split(self.row_batch)]
        for idx in order.split(batches):
            row, clock, left, right, incoming = states[idx].T
            pool = torch.stack((left, right, incoming), dim=1)
            pair = pool[:, [[1, 2], [0, 2], [0, 1]]].reshape(-1, 2)
            key, times, start, lengths, position = suffix_schedule(
                row.repeat_interleave(3), clock.repeat_interleave(3), pair, q, mixed)
            counts['unique_pairs'] += len(start)
            errors = self._forecast(key, times, counts)
            values = errors * X.B.weights(q[key[:, 0]], times, mixed)
            if mixed:
                values = accumulate(values, start, lengths)
            costs[idx] = values[position].reshape(-1, 3)
        scale = costs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)
        probs = (-(costs-costs.mean(1, keepdim=True))/scale).softmax(-1)
        if not torch.isfinite(probs).all():
            raise FloatingPointError('Nonfinite fixed-survivor probabilities')
        return Labels(costs, probs, counts)


def training_package(work, version, seed, device='cpu'):
    """Load only the ordinary training view, clock targets, output basis and frozen A6."""
    root, base, adapter, _ = R.package(work, version, seed, device)
    d = A.read_train(root/'train.pt', device)
    cfg = SimpleNamespace(work=work, out=R.ROOT/'runs'/R.CROSS)
    y, receipt = X.targets(cfg, version, 'train', d, device)
    if receipt['split'] != 'train':
        raise ValueError('Training split required')
    return d, y, A.load(root/'bases.pt', device), base, adapter


def demo(work, version, seed, rows):
    """Count the original first-round behaviour pools on a small training prefix."""
    R.guards()
    d, y, b, base, adapter = training_package(work, version, seed)
    if not 1 <= rows <= len(d['q']):
        raise ValueError('Specify a positive training prefix within the package')
    subset = {k:v[:rows] for k, v in d.items()}
    states = X.W.sample(subset, None, np.random.default_rng(A.SEEDS[seed]))
    label = FixedSurvivors(d, y, b, base, adapter)
    results = {}
    for mixed in (False, True):
        out = label(states, mixed=mixed)
        results['mixed' if mixed else 'terminal'] = dict(counts=out.counts,
            label_sha256=X.digest(out.probabilities), pool_sha256=X.digest(torch.as_tensor(states)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, default=R.ROOT/'build/acquisition_crossover_local_20261212')
    parser.add_argument('--version', choices=('v5b', 'v5c'), default='v5b')
    parser.add_argument('--seed', type=int, choices=tuple(A.SEEDS), default=17)
    parser.add_argument('--rows', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(demo(**vars(args)), indent=2))
