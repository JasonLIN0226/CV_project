"""Chunked score-function backward for frozen-world-model memory selection."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .sampled_risk import _costs, _walk


@dataclass(frozen=True)
class ReplayResult:
    """Detached diagnostics. The gradient of loss.mean() has already been accumulated."""

    loss: Tensor
    returns: Tensor
    log_prob: Tensor
    sampled_queries: int
    forecasts: int
    chunks: int
    forecast_batches: int


def _state(policy, world):
    """Detect train/eval changes, parameter replacement and tracked in-place modifications."""
    modules = tuple((id(m), m.training) for root in (policy, world) for m in root.modules())
    tensors = tuple((id(p), p._version, p.requires_grad)
                    for root in (policy, world) for p in (*root.parameters(), *root.buffers()))
    return modules, tensors


def _rng(device):
    states = [torch.random.get_rng_state()]
    if device.type == "cuda":
        states.append(torch.cuda.get_rng_state(device))
    elif device.type == "mps":
        states.append(torch.mps.get_rng_state())
    return states


def _inputs(rows, weights, budget, paths, chunk_size, tape, generator):
    if (rows.ndim != 1 or not len(rows) or rows.dtype != torch.long or weights.device != rows.device
            or weights.ndim not in (1, 2)):
        raise ValueError("Expected nonempty int64 rows and aligned [T] or [T, N] weights")
    if not all(type(x) is int for x in (budget, paths, chunk_size)) or min(budget, chunk_size) < 1 or paths < 2:
        raise ValueError("Expected positive integer budget, chunk_size and at least two paths")
    if weights.ndim == 1:
        weights = weights[:, None].expand(-1, len(rows))
    if (weights.size(1) != len(rows) or weights.requires_grad or not torch.isfinite(weights).all()
            or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("Expected finite, fixed nonnegative weights with a positive entry")
    shape = (*weights.shape, paths)
    if tape is None:
        tape = torch.rand(shape, device=rows.device, generator=generator)
    elif (generator is not None or tape.shape != shape or tape.device != rows.device
          or not tape.is_floating_point() or not ((tape >= 0) & (tape < 1)).all()):
        raise ValueError("Expected [T, N, K] draws in [0, 1) or a generator")
    return weights, tape


@torch.no_grad()
def _sample(policy, world, rows, weights, budget, tape, spans, deduplicate, check):
    steps, n, paths = tape.shape
    streams = rows.repeat_interleave(paths)
    old = torch.arange(budget, device=rows.device).expand(len(streams), -1)
    actions = rows.new_empty((steps, len(streams)))
    logs = costs = None
    requested = forecasts = batches = 0
    walk = _walk(policy, streams, budget, steps, tape)
    for start, end in spans:
        kept = []
        for t in range(start, end):
            memory, lp = next(walk)
            if logs is None:
                logs = lp.new_empty(steps, len(streams))
            if lp.dtype != logs.dtype:
                raise ValueError("Policy dtype must stay fixed")
            logs[t] = lp
            # Sorted unique items shift left starting at the deletion index.
            actions[t] = (old == memory).sum(1)
            old = memory
            kept.append(memory)
        block = weights[start:end]
        if (block > 0).any():
            def shifted(ids, times, slots):
                return world(ids, times + start, slots)

            part, requests, unique = _costs(shifted, rows, block, kept, paths, deduplicate)
            if costs is None:
                costs = part.new_zeros(steps, n, paths)
            if part.dtype != costs.dtype:
                raise ValueError("World-model cost dtype must stay fixed")
            costs[start:end] = part
            requested += requests
            forecasts += unique
            batches += 1
        check()
    returns = costs.flip(0).cumsum(0).flip(0)
    if not torch.isfinite(logs).all() or not torch.isfinite(returns).all():
        raise FloatingPointError("Nonfinite log probability or return")
    return actions, logs.view(steps, n, paths), returns, requested, forecasts, batches


def _rescore(policy, rows, slots, memory, actions, start):
    picked = []
    for t, action in enumerate(actions, start):
        clock = torch.full_like(rows, t)
        pool = torch.cat((memory, (clock+len(slots))[:, None]), 1)
        scores = policy(rows, clock, pool)
        if scores.shape != pool.shape or scores.device != rows.device or not scores.is_floating_point():
            raise ValueError("Expected one floating-point deletion logit per candidate")
        lp = scores.log_softmax(-1, dtype=torch.promote_types(scores.dtype, torch.float32))
        drop = action[:, None]
        picked.append(lp.gather(1, drop).squeeze(1))
        memory = pool.gather(1, slots + (slots >= drop).long())
    return memory, torch.stack(picked)


def sampled_replay_backward(policy: nn.Module, world_model: nn.Module, rows: Tensor, weights: Tensor, *,
                            budget: int, chunk_size: int, paths: int = 4, tape: Tensor | None = None,
                            generator: torch.Generator | None = None,
                            deduplicate: bool = True) -> ReplayResult:
    """Accumulate the gradient of sampled_risk(...).loss.mean() using chunked replay.

    The callbacks are deterministic, row-independent modules in eval mode. All
    policy parameters must be registered, the world model frozen. Each receives
    (rows, global_clock, chronological_indices) with the sampled_risk convention.
    Neither callback may draw random numbers, mutate inputs/state, or depend on
    external mutable state. The policy cannot inspect targets. Supply independent
    draws for each path. Leave gradients enabled when calling this function.

    Zero gradients before the call if needed. Clip and step once afterwards.
    Do not call backward on the detached result. Plain parameter gradients are
    accumulated, without optimizer, AMP scaling or distributed synchronization.
    Only one chunk of policy activations is live. Detached scalar trace storage
    still grows with steps × rows × paths. All clocks, including chunks with no
    queries, receive the full remaining return.
    """
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("Replay requires gradients enabled")
    if not isinstance(policy, nn.Module) or not isinstance(world_model, nn.Module):
        raise TypeError("Register deterministic policy and world model as nn.Modules")
    if any(m.training for root in (policy, world_model) for m in root.modules()):
        raise ValueError("Both modules and all submodules must be in eval mode")
    parameters = tuple(p for p in policy.parameters() if p.requires_grad)
    if not parameters or any(p.requires_grad for p in world_model.parameters()):
        raise ValueError("Expected a trainable policy and frozen world model")
    weights, tape = _inputs(rows, weights, budget, paths, chunk_size, tape, generator)
    state, rng = _state(policy, world_model), _rng(rows.device)

    def check():
        if _state(policy, world_model) != state:
            raise RuntimeError("Registered module state changed during sampling or replay")
        if any(not torch.equal(a, b) for a,b in zip(_rng(rows.device), rng)):
            raise RuntimeError("Random callback detected. Use deterministic modules")

    spans = [(s, min(s+chunk_size, len(weights))) for s in range(0, len(weights), chunk_size)]
    actions, logs, returns, requests, forecasts, batches = _sample(
        policy, world_model, rows, weights, budget, tape, spans, deduplicate, check)
    del tape
    streams = rows.repeat_interleave(paths)
    slots = torch.arange(budget, device=rows.device)
    memory = slots.expand(len(streams), -1)
    gradients = [None] * len(parameters)
    for start, end in spans:
        memory, logp = _rescore(policy, streams, slots, memory, actions[start:end], start)
        logp = logp.view(end-start, len(rows), paths)
        if logp.dtype != logs.dtype or not torch.equal(logp.detach(), logs[start:end]):
            raise RuntimeError("Chosen log probabilities changed during deterministic replay")
        future = returns[start:end]
        baseline = (future.sum(-1, keepdim=True) - future) / (paths-1)
        score = (logp * (future-baseline)).sum(0).mean(-1).mean()
        if not torch.isfinite(score):
            raise FloatingPointError("Nonfinite policy surrogate")
        if score.requires_grad:
            partial = torch.autograd.grad(score, parameters, allow_unused=True)
            for i, grad in enumerate(partial):
                if grad is not None:
                    if gradients[i] is None:
                        gradients[i] = grad.detach().clone()
                    else:
                        gradients[i].add_(grad)
            del partial
        del logp, score
        check()
    if all(g is None for g in gradients):
        raise RuntimeError("Replayed scores have no dependence on registered policy parameters")
    if any(not torch.isfinite(g).all() for g in gradients if g is not None):
        raise FloatingPointError("Nonfinite replay gradient")
    with torch.no_grad():
        for parameter, gradient in zip(parameters, gradients):
            if gradient is not None:
                if parameter.grad is None:
                    parameter.grad = gradient
                else:
                    parameter.grad.add_(gradient)
    return ReplayResult(returns[0].mean(-1), returns, logs, requests, forecasts, len(spans), batches)
