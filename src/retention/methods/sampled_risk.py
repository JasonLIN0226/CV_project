"""On-policy eviction from a stream of observations for an arbitrary fixed slot budget."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor


Callback = Callable[[Tensor, Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class SampledRisk:
    """Only loss carries gradients. Returns and log_prob have shape [steps, rows, paths]."""

    loss: Tensor
    returns: Tensor
    log_prob: Tensor
    sampled_queries: int
    forecasts: int


def _walk(
    logits: Callback, rows: Tensor, budget: int, steps: int, tape: Tensor | None
) -> Iterator[tuple[Tensor, Tensor | None]]:
    if rows.ndim != 1 or rows.dtype != torch.long or not rows.numel():
        raise ValueError("Expected a nonempty vector of int64 episode indices")
    if not isinstance(budget, int) or not isinstance(steps, int) or budget < 1 or steps < 1:
        raise ValueError("Expected a positive slot budget and number of decisions")
    slots = torch.arange(budget, device=rows.device)
    kept = slots.expand(len(rows), -1)
    for t in range(steps):
        clock = torch.full_like(rows, t)
        pool = torch.cat((kept, (clock + budget)[:, None]), dim=1)
        scores = logits(rows, clock, pool)
        if scores.shape != pool.shape or scores.device != rows.device or not scores.is_floating_point():
            raise ValueError("Expected one floating-point deletion logit per candidate")
        if tape is None:
            drop = scores.argmax(1, keepdim=True)
            logp = None
        else:
            lp = scores.log_softmax(-1, dtype=torch.promote_types(scores.dtype, torch.float32))
            cdf = lp.detach().exp()[:, :-1].cumsum(1)
            drop = (tape[t].reshape(-1, 1) >= cdf).sum(1, keepdim=True)
            logp = lp.gather(1, drop).squeeze(1)
        kept = pool.gather(1, slots + (slots >= drop).long())
        yield kept, logp


@torch.no_grad()
def greedy_memory(logits: Callback, rows: Tensor, *, budget: int, steps: int) -> Tensor:
    """Return chronological final indices, keeping only B slots per row between writes.

    See sampled_risk for the callback and clock convention. Equal logits drop
    the first tied slot. No forecasts or training targets are required.
    """
    for memory, _ in _walk(logits, rows, budget, steps, None):
        pass
    return memory


@torch.no_grad()
def _costs(
    cost: Callback, rows: Tensor, weights: Tensor, memories: list[Tensor], paths: int, deduplicate: bool
) -> tuple[Tensor, int, int]:
    t, i = weights.nonzero(as_tuple=True)
    chosen = torch.stack(memories).view(len(weights), len(rows), paths, -1)[t, i]
    key = torch.cat((rows[i, None], t[:, None]), 1).repeat_interleave(paths, dim=0)
    key = torch.cat((key, chosen.flatten(0, 1)), dim=1)
    requests = len(key)
    if deduplicate:
        key, inverse = torch.unique(key, dim=0, return_inverse=True)
    values = cost(key[:, 0], key[:, 1], key[:, 2:])
    if values.shape != (len(key),) or values.device != rows.device or not values.is_floating_point():
        raise ValueError("Expected one floating-point scalar cost per queried memory")
    if deduplicate:
        values = values[inverse]
    weighted = values.view(-1, paths) * weights[t, i, None]
    costs = weighted.new_zeros(*weights.shape, paths)
    costs[t, i] = weighted
    return costs, requests, len(key)


def sampled_risk(
    logits: Callback,
    cost: Callback,
    rows: Tensor,
    weights: Tensor,
    *,
    budget: int,
    paths: int = 4,
    tape: Tensor | None = None,
    generator: torch.Generator | None = None,
    deduplicate: bool = True,
) -> SampledRisk:
    """Sample equal-length histories. Minimize result.loss.mean() with a frozen world model.

    The initial memory contains frames 0 through B-1. At decision t, frame
    B+t arrives. Both callbacks receive vectors of episode IDs and zero-based
    decision times, and a matrix of chronological frame indices. Add any
    recent-context offset inside the callbacks when indexing the original data.

    logits(rows, t, pool) returns [M, B+1] finite logits for deleting each
    item. It must be causal and independent across paths. cost(rows, t, kept)
    returns [M] scalar errors for the selected B frames and may see targets.
    It is called once in no-grad mode for all nonzero-weight decisions. Merge
    repeated (row, t, kept) tuples only when costs are deterministic.

    Weights [T] or [T, N] specify unnormalized nonnegative query weights.
    Optional uniform draws [T, N, K] in [0, 1) must be independent for
    on-policy training. K >= 2 permits a leave-one-out cost-to-go baseline.
    The forward loss is per-row sampled risk. Its derivative is the score
    estimator, with no direct derivative through the frozen costs.
    """
    if (
        not isinstance(paths, int)
        or paths < 2
        or weights.ndim not in (1, 2)
        or rows.ndim != 1
        or weights.device != rows.device
    ):
        raise ValueError("Expected paths >= 2 and aligned weights and episode indices")
    if weights.ndim == 1:
        weights = weights[:, None].expand(-1, len(rows))
    if (
        weights.size(1) != len(rows)
        or weights.requires_grad
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or not (weights > 0).any()
    ):
        raise ValueError("Expected fixed finite nonnegative weights with at least one query")
    shape = (*weights.shape, paths)
    if tape is None:
        tape = torch.rand(shape, device=rows.device, generator=generator)
    elif (
        generator is not None
        or tape.shape != shape
        or tape.device != rows.device
        or not tape.is_floating_point()
        or not ((tape >= 0) & (tape < 1)).all()
    ):
        raise ValueError("Expected independent uniform draws [steps, rows, paths] or a generator")
    memories, logs = [], []
    for kept, logp in _walk(logits, rows.repeat_interleave(paths), budget, len(weights), tape):
        memories.append(kept)
        logs.append(logp)
    costs, submitted, forecasts = _costs(cost, rows, weights, memories, paths, deduplicate)
    returns = costs.flip(0).cumsum(0).flip(0)
    baseline = (returns.sum(-1, keepdim=True) - returns) / (paths - 1)
    log_prob = torch.stack(logs).view(shape)
    surrogate = (log_prob * (returns - baseline)).sum(0).mean(-1)
    loss = returns[0].mean(-1) + (surrogate - surrogate.detach())
    if not torch.isfinite(loss).all():
        raise FloatingPointError("Nonfinite sampled risk or log probability")
    return SampledRisk(loss, returns, log_prob.detach(), submitted, forecasts)
