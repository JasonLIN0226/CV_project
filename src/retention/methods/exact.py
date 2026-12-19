"""Exact marginalization over feasible memories for short streams."""
from itertools import combinations

import torch
from torch import Tensor

from .sampled_risk import Callback


def exact_risk(
    logits: Callback, cost: Callback, rows: Tensor, weights: Tensor, *, budget: int
) -> Tensor:
    """Return differentiable expected weighted cost per stream.

    Has the same callback contract as sampled_risk. States are chronological
    tuples of retained indices. Logits may depend on the retained records, the
    new item and public context, but not on hidden state from previous drops.
    Clock t inserts item budget+t. Costs are observed *after* that decision.
    """
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("Expected a positive integer slot budget")
    if rows.ndim != 1 or rows.dtype != torch.long or not len(rows):
        raise ValueError("Expected nonempty int64 row indices")
    if weights.ndim == 1:
        weights = weights[:, None].expand(-1, len(rows))
    if (weights.ndim != 2 or weights.shape[1] != len(rows)
            or weights.device != rows.device or weights.requires_grad
            or not weights.isfinite().all() or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("Expected fixed nonnegative cost weights [steps] or [steps, rows]")

    def evaluate(fn, ids, tick, states):
        records = torch.tensor(states, device=rows.device).repeat(len(ids), 1)
        index = ids.repeat_interleave(len(states))
        return fn(index, torch.full_like(index, tick), records)

    future = 0
    for t in reversed(range(len(weights))):
        incoming = budget + t
        pools = [pair + (incoming,) for pair in combinations(range(incoming), budget)]
        after = list(combinations(range(incoming + 1), budget))
        rank = {memory: i for i, memory in enumerate(after)}
        next_id = torch.tensor(
            [[rank[pool[:j] + pool[j + 1:]] for j in range(budget + 1)] for pool in pools],
            device=rows.device,
        )
        logits_t = evaluate(logits, rows, t, pools)
        if (logits_t.shape != (len(rows) * len(pools), budget + 1)
                or not logits_t.is_floating_point() or not logits_t.isfinite().all()):
            raise ValueError("Invalid deletion logits")
        probabilities = logits_t.reshape(len(rows), len(pools), budget + 1).softmax(-1)
        step = probabilities.new_zeros((len(rows), len(after)))
        active = weights[t] > 0
        if active.any():
            with torch.no_grad():
                costs = evaluate(cost, rows[active], t, after)
                if costs.shape != (int(active.sum()) * len(after),) or not costs.isfinite().all():
                    raise ValueError("Expected one finite scalar per retained set")
                step[active] = (costs.reshape(-1, len(after)) * weights[t, active, None]).to(step)
        future = (probabilities * (step + future)[:, next_id]).sum(-1)
    return future[:, 0]
