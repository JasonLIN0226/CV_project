"""Two-slot neural eviction with fixed costs or sampled terminal feedback.

Each row of X[..., T, D] contains a stream of causal features. For each row,
C[..., i, j] is the terminal cost of retaining i and j, with i < j. Average
over any unknown requests before fitting. The model never receives the cost
table. For pure imitation, supply a full-history forecast distance as
imitation_cost and avoid any pretraining on observed outcomes.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from time import perf_counter

import torch
from torch import Tensor, nn

from .sampled_risk import sampled_risk


class Policy(nn.Module):
    """Chronological old pair, incoming feature and public stream clock."""

    def __init__(self, feature_dim: int, width: int = 64):
        super().__init__()
        if feature_dim < 1 or width < 1:
            raise ValueError("Positive feature dimension and width required")
        self.feature_dim = feature_dim
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(3 * feature_dim + 1, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 3),
        )

    def forward(self, pool: Tensor, t: Tensor | int) -> Tensor:
        """One logit for dropping each item in [..., 3, D], t starts at 2."""
        if pool.shape[-2:] != (3, self.feature_dim):
            raise ValueError("Expected an old pair and an incoming feature")
        clock = torch.as_tensor(t, device=pool.device, dtype=pool.dtype)
        clock = torch.log1p(clock).expand(pool.shape[:-2]).unsqueeze(-1)
        return self.net(torch.cat((pool.flatten(-2), clock), dim=-1))

    @torch.no_grad()
    def step(self, memory: Tensor, incoming: Tensor, t: int) -> tuple[Tensor, Tensor]:
        """Deploy one write. Only the returned pair is needed for the next step."""
        pool = torch.cat((memory, incoming.unsqueeze(-2)), dim=-2)
        drop = self(pool, t).argmax(-1)
        idx = _survivors(drop)[..., None].expand(*drop.shape, 2, self.feature_dim)
        return pool.gather(-2, idx), drop

    def macs(self) -> tuple[int, int]:
        """Per pool, linear MACs for inference and training with detached features."""
        first = (3 * self.feature_dim + 1) * self.width
        rest = self.width**2 + 3 * self.width
        return first + rest, 2 * first + 3 * rest


@dataclass
class Run:
    policy: Policy
    stats: dict


@dataclass(frozen=True)
class Graph:
    pairs: Tensor
    pools: Tensor
    next_pair: Tensor
    counts: tuple[int, ...]


def graph(length: int, device="cpu") -> Graph:
    """Index pair i < j by j*(j-1)/2+i. Every prefix has contiguous pair IDs."""
    if length < 3:
        raise ValueError("At least three events are required to train a deletion")
    pairs = torch.tril_indices(length, length, -1, device=device).flip(0).T
    counts = tuple(math.comb(t, 2) for t in range(2, length))
    pools = torch.cat(
        [torch.cat((pairs[:m], pairs.new_full((m, 1), t)), 1) for t, m in enumerate(counts, 2)]
    )
    i, j, t = pools.T
    base = t * (t - 1) // 2
    return Graph(pairs, pools, torch.stack((base + j, base + i, j * (j - 1) // 2 + i), 1), counts)


def _features(X, model=None, *, minimum=3):
    x = torch.as_tensor(X)
    if x.ndim < 3 or not x.numel() or x.shape[-2] < minimum or not x.is_floating_point():
        raise ValueError(f"Expected nonempty floating X[...,T,D], T>={minimum}, with a batch dimension")
    if model is not None and x.shape[-1] != model.feature_dim:
        raise ValueError("Policy and input feature dimensions differ")
    x = x.detach().to(next(model.parameters())) if model is not None else x.detach().float()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite selector features")
    return x.flatten(0, -3), x.shape[:-2]


def _table(C, x, batch):
    c = torch.as_tensor(C, device=x.device).detach()
    n, t, _ = x.shape
    if c.ndim < 3 or c.shape[-2:] != (t, t) or c.numel() != n * t * t:
        raise ValueError("Expected one terminal [T,T] cost table per flattened trajectory")
    if len(batch) > 1 and c.ndim > 3 and c.shape[:-2] != batch:
        raise ValueError("Leading dimensions must match or be flattened")
    if c.is_complex():
        raise ValueError("Expected real costs")
    return c.reshape(n, t, t)


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _survivors(drop):
    slots = torch.arange(2, device=drop.device)
    return slots + (slots >= drop.unsqueeze(-1)).long()


@torch.no_grad()
def greedy(policy, X, *, trace=False):
    """Return chronological indices [...,2], or [...,T-1,2] including initial slots.

    A tie evicts the earliest tied item. Use Policy.step for streaming input.
    """
    x, batch = _features(X, policy, minimum=2)
    n, t, _ = x.shape
    memory = x[:, :2]
    pair = torch.arange(2, device=x.device).expand(n, 2)
    history = [pair] if trace else None
    for time in range(2, t):
        memory, drop = policy.step(memory, x[:, time], time)
        pool = torch.cat((pair, pair.new_full((n, 1), time)), dim=1)
        pair = pool.gather(1, _survivors(drop))
        if trace:
            history.append(pair)
    if trace:
        return torch.stack(history, 1).reshape(*batch, t - 1, 2)
    return pair.reshape(*batch, 2)


def _pack(c, nodes, x):
    prices = c[:, nodes.pairs[:, 0], nodes.pairs[:, 1]].to(x.dtype)
    if not torch.isfinite(prices).all():
        raise ValueError("Nonfinite upper triangular pair costs")
    return prices


def _dense(policy, x, prices, nodes, temperature, beta=None):
    """Use fixed labels when beta is supplied, else back up stochastic policy costs."""
    logits = policy(x[:, nodes.pools], nodes.pools[:, 2]) / temperature
    if beta is not None:
        labels = (-prices[:, nodes.next_pair] / beta).softmax(-1)
        return -(labels * logits.log_softmax(-1)).sum(-1).mean(1)
    value = prices
    probs = logits.softmax(-1).split(nodes.counts, dim=1)
    branches = nodes.next_pair.split(nodes.counts)
    for p, ids in reversed(list(zip(probs, branches))):
        value = (p * value[:, ids]).sum(-1)
    return value[:, 0]


def exact_cost(policy, X, C, *, temperature=1.0):
    """Differentiable stochastic terminal cost under the current follow-up policy."""
    x, shape = _features(X, policy)
    nodes = graph(x.shape[1], x.device)
    prices = _pack(_table(C, x, shape), nodes, x)
    return _dense(policy, x, prices, nodes, _positive(temperature, "temperature")).reshape(shape)


def ce_loss(policy, X, C, *, beta=0.1, temperature=1.0):
    """Cross entropy over all feasible pools using fixed-survivor terminal costs."""
    x, shape = _features(X, policy)
    nodes = graph(x.shape[1], x.device)
    prices = _pack(_table(C, x, shape), nodes, x)
    return _dense(
        policy, x, prices, nodes, _positive(temperature, "temperature"), _positive(beta, "beta")
    ).reshape(shape)


def _sample(policy, x, c, rows, paths, temperature, generator=None, tape=None):
    def scores(ids, clock, pool):
        return policy(x[ids[:, None], pool], clock + 2) / temperature

    def cost(ids, clock, kept):
        val = c(ids, kept) if callable(c) else c[ids, kept[:, 0], kept[:, 1]]
        val = torch.as_tensor(val, device=x.device, dtype=x.dtype).detach()
        if val.shape != ids.shape or not torch.isfinite(val).all():
            raise ValueError("Expected one finite cost per visited terminal pair")
        return val

    weights = x.new_zeros(x.shape[1] - 2)
    weights[-1] = 1
    return sampled_risk(
        scores,
        cost,
        rows,
        weights,
        budget=2,
        paths=paths,
        generator=generator,
        tape=tape,
        deduplicate=True,
    )


def sampled_loss(policy, X, C, *, paths=4, temperature=1.0, generator=None, tape=None):
    """Per-history REINFORCE loss with detached leave-one-out terminal returns.

    C can be a table or a deterministic function (flat_row_ids, final_pairs)
    returning one scalar per row. Only visited terminal costs are queried.
    tape, when supplied for checks, has shape [T-2, flattened_batch, paths].
    """
    x, shape = _features(X, policy)
    c = C if callable(C) else _table(C, x, shape)
    rows = torch.arange(len(x), device=x.device)
    out = _sample(policy, x, c, rows, paths, _positive(temperature, "temperature"), generator, tape)
    return out.loss.reshape(shape)


def _digest(policy):
    h = hashlib.sha256()
    for k, v in policy.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _path_groups(ix, offset, t, paths):
    if paths is not None:
        return [(paths, ix)]
    lo, rem = divmod(t * (t - 1), 6)
    if not rem:
        return [(max(2, lo), ix)]
    order = torch.arange(offset, offset + len(ix), device=ix.device)
    extra = ((order + 1) * rem + 3) // 6 > (order * rem + 3) // 6
    return [(k, rows) for k, rows in ((lo, ix[~extra]), (lo + 1, ix[extra])) if len(rows)]


def fit(
    X,
    C,
    *,
    mode="exact",
    imitation_cost=None,
    initial=None,
    seed=17,
    width=64,
    epochs=30,
    batch_size=64,
    paths=None,
    beta=0.1,
    temperature=1.0,
    lr=1e-3,
    weight_decay=1e-4,
    clip=1.0,
) -> Run:
    """Fit the final checkpoint on equal-length streams, with no validation selection.

    * ce uses every legal pool with fixed-survivor soft labels.
    * exact differentiates through every own-policy continuation.
    * imitation applies the identical exact optimizer to imitation_cost.
    * sampled uses visited pairs only. C can be a callable as in sampled_loss.

    Starting weights are copied before creating a fresh AdamW. With paths=None
    allocate approximately T*(T-1)/6 paths per row, matching dense selector
    work to the nearest total number of paths (minimum two for T=3).
    """
    if mode not in ("ce", "exact", "sampled", "imitation"):
        raise ValueError("Use ce, exact, sampled or imitation")
    if mode == "imitation" and imitation_cost is None:
        raise ValueError("Supply an independent full-history forecast imitation table")
    if not isinstance(epochs, int) or epochs < 0 or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Expected nonnegative epochs and positive batch size")
    if paths is not None and (not isinstance(paths, int) or paths < 2):
        raise ValueError("Sampled training requires at least two paths")
    for key, v in (("temperature", temperature), ("beta", beta), ("clip", clip), ("lr", lr)):
        _positive(v, key)
    start = perf_counter()
    x, shape = _features(X)
    n, t, d = x.shape
    if initial is None:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = Policy(d, width)
    else:
        model = deepcopy(initial.policy if isinstance(initial, Run) else initial)
        if not isinstance(model, Policy) or model.feature_dim != d:
            raise ValueError("Supply a Policy or Run for the same feature dimension")
    model = model.to(x).requires_grad_(True).train()
    initial_hash = _digest(model)
    source = imitation_cost if mode == "imitation" else C
    if callable(source) and mode != "sampled":
        raise ValueError("A callable terminal cost is supported for sampled training only")
    c = source if callable(source) else _table(source, x, shape)
    nodes = None if mode == "sampled" else graph(t, x.device)
    if nodes is not None:
        prices = _pack(c, nodes, x)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    shuffle = torch.Generator(device=x.device).manual_seed(seed)
    generator = torch.Generator(device=x.device).manual_seed(seed + 51000)
    order = hashlib.sha256()
    history = []
    samples = visited = updates = 0
    for e in range(epochs):
        epoch_loss = 0.0
        perm = torch.randperm(n, device=x.device, generator=shuffle)
        order.update(perm.cpu().numpy().tobytes())
        for j, ix in enumerate(perm.split(batch_size)):
            opt.zero_grad(set_to_none=True)
            if mode == "sampled":
                pieces = []
                for k, idx in _path_groups(ix, e * n + j * batch_size, t, paths):
                    out = _sample(model, x, c, idx, k, temperature, generator)
                    pieces.append(out.loss)
                    samples += out.sampled_queries
                    visited += out.forecasts
                loss = torch.cat(pieces).mean()
            else:
                loss = _dense(
                    model, x[ix], prices[ix], nodes, temperature, beta if mode == "ce" else None
                ).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            opt.step()
            updates += 1
            epoch_loss += loss.detach().item() * len(ix)
        history.append(epoch_loss / n)
    dense = n * epochs * math.comb(t, 3)
    pools = (t - 2) * samples if mode == "sampled" else dense
    infer, train = model.macs()
    stats = dict(
        mode=mode,
        seed=seed,
        rows=n,
        events=t,
        features=d,
        width=model.width,
        epochs=epochs,
        batch_size=batch_size,
        updates=updates,
        lr=lr,
        weight_decay=weight_decay,
        temperature=temperature,
        beta=beta,
        clip=clip,
        loss=history,
        initial_sha256=initial_hash,
        final_sha256=_digest(model),
        order_sha256=order.hexdigest(),
        paths=paths,
        sampled_paths=samples,
        sampled_distinct_pair_reads=visited,
        callback=callable(c),
        dense_pair_count=n * math.comb(t, 2),
        dense_pools=dense,
        scored_pools=pools,
        parameters=sum(p.numel() for p in model.parameters()),
        sampler_seed=seed + 51000,
        linear_macs=pools * train,
        greedy_macs_per_history=infer * (t - 2),
        feature_bytes_per_pair=2 * d * x.element_size(),
        seconds=perf_counter() - start,
    )
    return Run(model.eval(), stats)


def compare(
    X,
    C,
    *,
    imitation_cost,
    seed=17,
    width=64,
    pretrain_epochs=30,
    epochs=30,
    batch_size=64,
    paths=None,
    beta=0.1,
    temperature=1.0,
    lr=1e-3,
    weight_decay=1e-4,
    clip=1.0,
):
    """Compare matched continuations. Repeat per selector and world-model seed.

    B0 is the unchanged common start. Stats are per arm, so include B0's
    pretraining cost separately for each warm-started method.
    """
    options = dict(
        seed=seed,
        width=width,
        batch_size=batch_size,
        beta=beta,
        temperature=temperature,
        lr=lr,
        weight_decay=weight_decay,
        clip=clip,
    )
    b0 = fit(X, C, mode="ce", epochs=pretrain_epochs, **options)
    arms = {"b0": b0}
    for key in ("ce", "exact", "sampled", "imitation"):
        arms[key] = fit(
            X,
            C,
            mode=key,
            initial=b0,
            epochs=epochs,
            imitation_cost=imitation_cost,
            paths=paths if key == "sampled" else None,
            **options,
        )
    return arms
