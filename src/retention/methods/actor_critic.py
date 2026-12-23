"""Sampled backward actor-critic for chronological, irreversible deletion.

The CPU solver consumes causal features and a frozen cost callback. It stores
sampled paths for one pass, never a table over all reachable memories.
"""

from dataclasses import dataclass
import math
from typing import Protocol

import torch
from torch import Tensor, nn

from .sampled_risk import _costs, greedy_memory


class Streams(Protocol):
    """Rows index recorded episodes. Decision t admits item budget+t."""

    budget: int
    steps: Tensor

    def features(self, rows: Tensor, clock: Tensor, pool: Tensor) -> Tensor:
        """Return float32 features [batch, budget+1, dim] using only the prefix."""
        ...

    def weights(self, steps: int) -> Tensor:
        """Return nonnegative loss weights, one per decision."""
        ...

    def cost(self, rows: Tensor, clock: Tensor, kept: Tensor) -> Tensor:
        """Evaluate the visited post-deletion memories, once per unique request."""
        ...


@dataclass(frozen=True)
class Settings:
    paths: int = 16
    passes: int = 3
    landmarks: int = 256
    rank: int = 24
    clock_terms: int = 8
    scale: float = 0.6
    ridge: float = 0.1
    temperature: float = 0.01

    def __post_init__(self):
        for n in (self.paths, self.passes, self.landmarks, self.rank, self.clock_terms):
            if type(n) is not int or n < 1:
                raise ValueError("Expected positive integer dimensions")
        if self.paths % 2 or self.landmarks < 2 or self.rank > self.landmarks:
            raise ValueError("Use even paths and 1 <= rank <= landmarks with at least two landmarks")
        if any(not math.isfinite(x) or x <= 0 for x in (self.scale, self.ridge, self.temperature)):
            raise ValueError("Bandwidth factor, penalty and temperature must be finite and positive")


@dataclass(frozen=True)
class Fit:
    actor: "Actor"
    decisions: int
    requests: int
    forecasts: int


def kernel(x, points, scale):
    distance = x.square().sum(-1, keepdim=True) + points.square().sum(-1) - 2 * (x @ points.T)
    return (-distance.clamp_min(0) / (2 * scale.square())).exp()


def cross(z):
    """Average ordered outer products within each chronological survivor set."""
    if z.size(1) == 1:
        return z[:, 0, :, None] * z[:, 0, None, :]
    left = z.cumsum(1)[:, :-1]
    return (left.transpose(1, 2) @ z[:, 1:]) / math.comb(z.size(1), 2)


def energies(z, matrix):
    """Score every deletion by subtracting pairs incident to that item."""
    u = z @ matrix
    if z.size(1) == 2:
        return (u * z).sum(-1).flip(1)
    before = u.cumsum(1) - u
    after = z.sum(1, keepdim=True) - z.cumsum(1)
    total = (before * z).sum((-1, -2))[:, None]
    return (total - (before * z + u * after).sum(-1)) / math.comb(z.size(1) - 1, 2)


class Actor(nn.Module):
    """The complete deployment state. No critic, targets or future data required."""

    def __init__(self, landmarks, scale, transform, freq, weights):
        super().__init__()
        self.register_buffer("landmarks", landmarks)
        self.register_buffer("scale", scale)
        self.register_buffer("transform", transform)
        self.register_buffer("freq", freq)
        self.register_buffer("weights", weights)

    def basis(self, clock):
        return ((clock.double()[..., None] + 0.5) * self.freq).cos()

    def embed(self, x):
        u = (kernel(x, self.landmarks, self.scale) @ self.transform).double().tanh()
        return torch.cat((torch.ones_like(u[..., :1]), u), -1)

    def forward(self, x, clock):
        z = self.embed(x)
        if torch.all(clock == clock[0]):
            matrix = torch.einsum("i,ijk->jk", self.basis(clock[0]), self.weights)
        else:
            matrix = torch.einsum("bi,ijk->bjk", self.basis(clock), self.weights)
        return energies(z, matrix)

    @torch.no_grad()
    def select(self, data: Streams, rows: Tensor, batch_size=64):
        """Greedy eviction. Return final indices in the requested row order."""
        lengths = data.steps[rows]
        result = rows.new_empty(len(rows), data.budget)
        for n in lengths.unique().tolist():
            for ix in (lengths == n).nonzero().flatten().split(batch_size):
                result[ix] = greedy_memory(
                    lambda r, t, p: self(data.features(r, t, p), t),
                    rows[ix], budget=data.budget, steps=n,
                )
        return result


def _init(data, ids, seed, length, cfg):
    rng = torch.Generator().manual_seed(seed + 781)
    rows = ids[torch.randint(len(ids), (cfg.landmarks,), generator=rng)]
    clock = (torch.rand(len(rows), generator=rng) * data.steps[rows]).long()
    b = data.budget
    previous = torch.stack([torch.randperm(int(t) + b, generator=rng)[:b].sort().values for t in clock])
    pool = torch.cat((previous, (clock + b)[:, None]), 1)
    points = data.features(rows, clock, pool)[:, -1].clone()
    scale = torch.pdist(points).median().clamp_min(1.e-4) * cfg.scale
    gram = kernel(points.double(), points.double(), scale.double())
    vals, vec = torch.linalg.eigh(gram)
    transform = vec[:, -cfg.rank:] / vals[-cfg.rank:].clamp_min(1.e-4).sqrt()
    freq = torch.arange(min(cfg.clock_terms, length), dtype=torch.float64) * math.pi / length
    weights = torch.zeros(len(freq), cfg.rank + 1, cfg.rank + 1, dtype=torch.float64)
    return Actor(points, scale, transform.float(), freq, weights)


def _roll(data, ids, n, actor, k, iteration, rng):
    rows = ids.repeat_interleave(k)
    b = data.budget
    slots = torch.arange(b)
    kept = slots.expand(len(rows), -1)
    memories, drops = [kept], []
    learned = torch.arange(len(rows)) % k >= k // 2
    for t in range(n):
        clock = torch.full_like(rows, t)
        pool = torch.cat((kept, (clock + b)[:, None]), 1)
        u = torch.rand(len(rows), generator=rng, dtype=torch.float64)
        drop = (u * (t + b + 1)).long().clamp(max=b)
        if iteration:
            r, ct, p = rows[learned], clock[learned], pool[learned]
            scores = actor(data.features(r, ct, p), ct)
            drop[learned] = (u[learned, None] >= scores.softmax(1).cumsum(1)[:, :-1]).sum(1)
        kept = pool.gather(1, slots + (slots >= drop[:, None]).long())
        memories.append(kept)
        drops.append(drop)
    w = data.weights(n)
    if w.shape != (n,) or not torch.isfinite(w).all() or (w < 0).any() or not w.any():
        raise ValueError("Require one finite nonnegative weight per clock and positive total weight")
    costs, requests, forecasts = _costs(data.cost, ids, w[:, None].expand(-1, len(ids)), memories[1:], k, True)
    if not torch.isfinite(costs).all():
        raise ValueError("Nonfinite world-model cost")
    return (rows, memories, drops, costs.view(n, -1).double()), requests, forecasts


def ridge(phi, target, penalty):
    x = phi.flatten(1)
    gram = x.T @ x
    gram.diagonal().add_(penalty)
    return torch.linalg.solve(gram, x.T @ target).reshape(phi.shape[1:])


@torch.no_grad()
def fit(data: Streams, ids: Tensor, *, seed: int, settings: Settings = Settings()) -> Fit:
    """Fit on training IDs only. seed is the actor seed, not the world-model ID."""
    if (ids.ndim != 1 or ids.dtype != torch.long or ids.device.type != "cpu" or not len(ids)
            or (ids < 0).any() or (ids >= len(data.steps)).any() or data.budget < 1):
        raise ValueError("Expected valid training IDs and a positive slot budget")
    lengths = data.steps[ids]
    if lengths.dtype != torch.long or lengths.ndim != 1 or (lengths < 1).any():
        raise ValueError("Each training episode must include at least one decision")
    cfg = settings
    length = int(lengths.max())
    actor = _init(data, ids, seed, length, cfg)
    basis = actor.basis(torch.arange(length))
    rng = torch.Generator().manual_seed(seed + 2000)
    requests = forecasts = decisions = 0
    for iteration in range(cfg.passes):
        paths = {}
        for n in lengths.unique().tolist():
            paths[n], total, unique = _roll(data, ids[lengths == n], n, actor, cfg.paths, iteration, rng)
            requests += total
            forecasts += unique
            decisions += n * len(paths[n][0])
        local = actor.weights.new_empty(length, *actor.weights.shape[1:])
        future = {}
        for t in reversed(range(length)):
            samples, targets, pools = [], [], {}
            for n, (rows, memories, drops, costs) in paths.items():
                if t >= n:
                    continue
                clock = torch.full_like(rows, t)
                pool = torch.cat((memories[t], (clock + data.budget)[:, None]), 1)
                z = actor.embed(data.features(rows, clock, pool))
                # Use features in the decision pool, including any pool-dependent inputs.
                slots = torch.arange(data.budget)
                keep = slots + (slots >= drops[t][:, None]).long()
                samples.append(cross(z[torch.arange(len(rows))[:, None], keep]))
                targets.append(costs[t] + future.get(n, 0.0))
                pools[n] = z
            value = ridge(torch.cat(samples), torch.cat(targets), cfg.ridge)
            old = torch.einsum("i,ijk->jk", basis[t], actor.weights)
            local[t] = 0.5 * (old - value / cfg.temperature)
            for n, z in pools.items():
                future[n] = (energies(z, local[t]).softmax(1) * energies(z, value)).sum(1)
        coefficients = torch.linalg.lstsq(basis, local.flatten(1)).solution
        actor.weights.copy_(coefficients.view_as(actor.weights))
        if not torch.isfinite(actor.weights).all():
            raise ArithmeticError("Nonfinite actor coefficients")
    return Fit(actor.eval(), decisions, requests, forecasts)


def load(path) -> Actor:
    """Read only numeric deployment buffers. No Python objects are deserialized."""
    import numpy as np

    with np.load(path, allow_pickle=False) as state:
        params = {k: torch.from_numpy(state[k]) for k in ("landmarks", "scale", "transform", "freq", "weights")}
    actor = Actor(**params)
    d = actor.transform.shape[1] + 1
    if (actor.landmarks.ndim != 2 or actor.transform.shape[0] != len(actor.landmarks)
            or actor.scale.ndim or actor.scale <= 0 or actor.freq.ndim != 1
            or actor.weights.shape != (len(actor.freq), d, d)
            or not all(torch.isfinite(t).all() for t in actor.buffers())):
        raise ValueError("Invalid saved actor")
    return actor.eval()
