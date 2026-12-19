"""Reservoir rollouts and two-stage retrieval for a SPACE-style control.

This module does not include the released controller or its safeguards.
"""

from operator import index

import torch
from torch.nn.functional import normalize

from .stream import rescore


@torch.no_grad()
def rollout_costs(pool, continuation, cost, *, seen, seed, paths=1):
    """Average offline cost per step and first deletion, shape [horizon, B+1].

    pool contains B residents and the incoming timestamp. seen includes the
    incoming observation and every eligible observation before it. Each path
    shares later reservoir draws across first deletions. For each decision,
    cost(time, kept) evaluates [paths, B+1, B] survivors and returns scalar
    costs of shape [paths, B+1]. Future continuations are training inputs only.
    """
    pool = tuple(map(index, pool))
    later = tuple(map(index, continuation))
    times = pool + later
    if len(pool) < 2 or times[0] < 0 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Expected a chronological full pool and its continuation")
    if index(seen) < len(pool) or index(paths) < 1:
        raise ValueError("Expected enough observed records and a positive path count")
    budget = len(pool) - 1
    pos = torch.arange(budget)
    drop = torch.arange(budget + 1)[:, None]
    pairs = torch.tensor(pool)[pos + (pos >= drop).long()]
    kept = pairs.expand(paths, -1, -1).clone()
    generator = torch.Generator().manual_seed(seed)
    values = []
    for t, clock in enumerate((pool[-1], *later)):
        if t:
            candidates = torch.cat((kept, kept.new_full((*kept.shape[:2], 1), clock)), dim=-1)
            drop = torch.randint(seen + t, (paths, 1, 1), generator=generator).clamp_max(budget)
            survivors = pos + (pos >= drop).long()
            kept = candidates.gather(-1, survivors.expand_as(kept))
        row = torch.as_tensor(cost(clock, kept))
        if row.shape != kept.shape[:2] or not row.is_floating_point() or not torch.isfinite(row).all():
            raise ValueError("Expected a finite floating cost per path and initial deletion")
        values.append(row.mean(0))
    return torch.stack(values)


class RetrievalBank:
    """Two cosine searches over training states, then their candidate deletions."""

    def __init__(self, features, costs, *, state_k=32, action_k=32):
        features = torch.as_tensor(features, dtype=torch.float32).detach()
        costs = torch.as_tensor(costs, device=features.device, dtype=features.dtype).detach()
        if features.ndim != 3 or not features.numel() or costs.shape != features.shape[:2]:
            raise ValueError("Expected features [N,A,D] and costs [N,A]")
        if not torch.isfinite(features).all() or not torch.isfinite(costs).all():
            raise ValueError("Nonfinite training data")
        if min(index(state_k), index(action_k)) < 1:
            raise ValueError("Expected positive neighbor counts")
        self.actions = normalize(features, dim=-1)
        self.states = normalize(self.actions.mean(1), dim=-1)
        self.relative = costs - costs.mean(1, keepdim=True)
        self.state_k = min(state_k, len(features))
        self.action_k = min(action_k, self.state_k * features.shape[1])

    @torch.no_grad()
    def query(self, features):
        """Score all B+1 deletions from current causal feature rows [B+1,D]."""
        q = torch.as_tensor(features, device=self.actions.device, dtype=self.actions.dtype)
        if q.shape != self.actions.shape[1:] or not torch.isfinite(q).all():
            raise ValueError("Expected a finite feature vector per deletion")
        q = normalize(q, dim=-1)
        proximity = self.states @ normalize(q.mean(0), dim=0)
        states = proximity.topk(self.state_k).indices
        neighbors = self.actions[states].flatten(0, 1)
        costs = self.relative[states].flatten()
        hits = (q @ neighbors.T).topk(self.action_k, dim=-1).indices
        return costs[hits].mean(-1)


def online(bank, budget, features):
    """Choose the deletion with lowest retrieved cost at each overflow."""
    if bank.actions.shape[1] != budget + 1:
        raise ValueError("Bank and deployed budgets differ")
    return rescore(budget, lambda pool, **ctx: bank.query(features(pool, **ctx)))
