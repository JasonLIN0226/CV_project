"""Our deletion scorer on Motion v2 trained on its exact expected loss (development version 3; exploratory).

Why. The registered students imitate a softened copy of each future's realised deletion costs
(environments/motion_v2/step34_students.py), and version 2 imitates the best pair still reachable after the
fact (methods/deletion_cost/motion_v2.py). Both targets are functions of one realised future. What a causal
scorer can act on is the expected loss of a deletion given what it sees, under the decisions it will itself
make afterwards. With B = 2 that expectation needs no label and no sampling: after frame a has arrived the
memory is one of C(a, 2) pairs, so an episode with n = q - 3 legal frames has C(n, 3) decision states in
all (at most 5,456 here). For a stochastic deletion policy pi,

    W_q(i, j)     = table[i, j]                                    loss of the final pair under the frozen readers
    W_{c-1}(i, j) = sum_e pi(e | clock c, pool (i, j, c - 4)) * W_c(pool without e)

and the risk of the episode is W_5(0, 1). `risk` computes it for a batch of episodes and is differentiable in
the scorer's weights: its gradient is the all-action policy gradient with the exact on-policy state weights
and the exact cost-to-go of the policy itself. No teacher, no label temperature, no behaviour-policy states,
no minimum over futures.

Unchanged from version 2: the scorer (ScorerV2: a zero-initialised residual on the readers' pooling salience,
so step 0 is the attention policy), its inputs (step34_core.causal_features), the all-pairs loss tables, the
fresh scenes, and greedy deployment (largest deletion logit is dropped, ties drop the oldest).

    pack             padded tensors of a list of episodes (features, reader scores, loss tables)
    stage_logits     deletion logits of every state of one arrival, for a batch of episodes
    risk             exact expected final loss of the soft policy (training objective), or of the greedy one
    greedy           the greedy policy's final pair of each episode (what is deployed and scored)
    brute_force      the same expectation by plain recursion over single states (an independent check)
    calibrate_alpha  prior sharpness at which the soft attention policy is close to the greedy one
    train            AdamW on `risk`; returns the last checkpoint and the best one on dev
    salient_rule     a hand rule from observable salience only (control): drop the middle of three salient frames

Development version 4 (exploratory) changes what the learned part of the scorer reads, and nothing else.
Version 3 fitted its training scenes (half of attention's loss) and tied attention on new ones, while
salient_rule reached the cue pair on every split. ScorerV2's residual reads frame and action features; the
candidates' salience reaches the logit only through the fixed term -alpha * log salience, so the rule's
condition is not among its inputs.

    pool_statistics  ten numbers the readers and the clock give about a pool: the three saliences, their
                     logarithms, and the two gaps between neighbouring candidates
    StatScorer       -alpha * log salience + a zero-initialised MLP of pool_statistics (three deletion logits),
                     with ScorerV2's frame residual added when frames=True; step 0 is the attention policy
    single_state_logits, reference_rollout   the single-state path of any of these scorers (checks only)
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import motion_v2 as dc

PRIOR_FLOOR = 1e-12          # dc.observe clips the salience at this value before the logarithm
STAT_DIM = 10                # pool_statistics
STAT_FLOOR = 1e-6            # the salience is clipped at this value before the logarithm the statistics hold


class Pack(NamedTuple):
    ids: list                # episode ids
    q: torch.Tensor          # [E] query clocks
    p: torch.Tensor          # [E, T, 128] projected features, zero after the query
    prefix: torch.Tensor     # [E, T, 2] cumulative executed actions
    scores: torch.Tensor     # [E, 3, T, T] float64 raw reader scores [reader, clock, frame]
    loss: torch.Tensor       # [E, N, N] mean(+3, +6) position loss of each final pair (0 where undefined)
    log1p: torch.Tensor      # [T + 1] log1p(age), float32 as step34_core.causal_features rounds it
    tri: list                # tri[a] = (I, J): the resident pairs i < j < a of arrival a, row-major
    pos: list                # pos[a][i, j] = index of (i, j) in tri[a]


def pack(assets, episodes, tables, device):
    """Padded tensors of `episodes` on `device`; tables: {episode id: [2, n, n]} from dc.pair_table."""
    qs = [int(ep["rec"]["query"]) for ep in episodes]
    T, N, E = max(qs) + 1, max(qs) - 3, len(episodes)
    p = np.zeros((E, T, episodes[0]["p"].shape[1]), np.float32)
    prefix = np.zeros((E, T, 2), np.float32)
    scores = np.zeros((E, 3, T, T), np.float64)
    loss = np.zeros((E, N, N), np.float32)
    for e, (ep, q) in enumerate(zip(episodes, qs)):
        p[e, :q + 1], prefix[e, :q + 1] = ep["p"][:q + 1], ep["prefix"][:q + 1]
        scores[e, :, :q + 1, :q + 1] = assets.attention_tables(ep)
        table = np.asarray(tables[ep["rec"]["id"]], np.float64).mean(0)
        if table.shape != (q - 3, q - 3):
            raise ValueError(f"loss table of {ep['rec']['id']} is not [{q - 3}, {q - 3}]")
        loss[e, :q - 3, :q - 3] = np.where(np.isfinite(table), table, 0.0)
    tri, pos = [None, None], [None, None]
    for a in range(2, N):
        I, J = torch.triu_indices(a, a, 1)
        index = torch.full((a, a), -1, dtype=torch.long)
        index[I, J] = torch.arange(len(I))
        tri.append((I.to(device), J.to(device)))
        pos.append(index.to(device))
    return Pack([ep["rec"]["id"] for ep in episodes], torch.as_tensor(qs, device=device),
                torch.as_tensor(p, device=device), torch.as_tensor(prefix, device=device),
                torch.as_tensor(scores, device=device), torch.as_tensor(loss, device=device),
                torch.as_tensor(np.log1p(np.arange(T + 1)).astype(np.float32), device=device), tri, pos)


def _features(pk, rows, a):
    """causal_features of every candidate 0..a at clock a + 4: items [B, a + 1, 259], context [B, 524]."""
    c, B = a + 4, len(rows)
    P, F = pk.p[rows], pk.prefix[rows]
    pt = P[:, :a + 1]
    age = pk.log1p[c - torch.arange(a + 1, device=P.device)]
    items = torch.cat([pt, pt - P[:, c, None], age[None, :, None].expand(B, -1, -1),
                       F[:, c, None] - F[:, :a + 1]], -1)
    recent = torch.arange(3, -1, -1, device=P.device, dtype=P.dtype)                 # clock - times
    context = torch.cat([P[:, c - 3:c + 1].reshape(B, -1), recent.expand(B, -1),
                         (F[:, c, None] - F[:, c - 3:c + 1]).reshape(B, -1)], -1)
    return items, context


def tensor_norm(norm, device):
    return {k: torch.as_tensor(np.asarray(v, np.float32), device=device) for k, v in norm.items()}


def fit_normalization(pk, stats=False):
    """Mean and std of the scorer inputs over every (clock, candidate) of the pack's episodes (dc.fit_normalization's form).

    stats=True adds those of pool_statistics over every decision state (StatScorer)."""
    items, context = [], []
    total, squares, count = torch.zeros(STAT_DIM, dtype=torch.float64, device=pk.q.device), 0.0, 0
    for a in range(2, int(pk.q.max()) - 3):
        rows = torch.nonzero(pk.q - 4 >= a)[:, 0]
        x, c = _features(pk, rows, a)
        items.append(x.reshape(-1, x.shape[-1]).double())
        context.append(c.double())
        if stats:
            I, J = pk.tri[a]
            z = pool_statistics(_pool_salience(pk, rows, a, I, J, False), J - I, a - J).reshape(-1, STAT_DIM)
            total, squares, count = total + z.sum(0), squares + (z * z).sum(0), count + len(z)
    items, context = torch.cat(items), torch.cat(context)
    out = {"items_mean": items.mean(0).cpu().numpy(), "items_std": items.std(0).cpu().numpy() + 1e-4,
           "context_mean": context.mean(0).cpu().numpy(), "context_std": context.std(0).cpu().numpy() + 1e-4}
    if stats:
        mean = total / count
        out.update(stats_mean=mean.cpu().numpy(),
                   stats_std=(squares / count - mean * mean).clamp_min(0).sqrt().cpu().numpy() + 1e-4)
    return out


def identity_norm():
    """dc.identity_norm with the pool statistics left unchanged as well."""
    return {**dc.identity_norm(), "stats_mean": np.zeros(STAT_DIM), "stats_std": np.ones(STAT_DIM)}


def pool_statistics(salience, first_gap, second_gap):
    """What the readers and the clock say about a pool, [..., STAT_DIM] float64.

    salience [..., 3]: mean reader softmax over the pool (older resident, newer resident, arrival). The gaps, in
    frames, are those between the two residents and between the newer resident and the arrival. Holds the three
    saliences, their logarithms (clipped at STAT_FLOOR), the two gaps, and log1p of the two gaps."""
    gaps = torch.stack([g.to(salience.dtype).expand(salience.shape[:-1]) for g in (first_gap, second_gap)], -1)
    return torch.cat([salience, torch.log(salience.clamp_min(STAT_FLOOR)), gaps, torch.log1p(gaps)], -1)


def pool_statistics_reference(salience, pool):
    """pool_statistics of one state in plain Python (a check): salience [3] of the pool (i, j, a)."""
    i, j, a = (int(t) for t in pool)
    s = [float(v) for v in salience]
    return np.array(s + [math.log(max(v, STAT_FLOOR)) for v in s] + [j - i, a - j, math.log1p(j - i), math.log1p(a - j)])


class StatScorer(nn.Module):
    """Deletion logits = -alpha * log salience + a zero-initialised MLP of the pool's statistics, plus ScorerV2's
    residual on frame features when frames=True. Untrained, it is the attention policy."""

    def __init__(self, width=256, frames=False):
        super().__init__()
        if frames:
            frame = dc.ScorerV2(width)
            self.phi, self.head = frame.phi, frame.head
        self.stats = nn.Sequential(nn.Linear(STAT_DIM, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                   nn.Linear(width, 3))
        nn.init.zeros_(self.stats[-1].weight)
        nn.init.zeros_(self.stats[-1].bias)
        self.alpha = nn.Parameter(torch.ones(()))

    def forward(self, items, context, prior, stats):
        """Single states: items [b, 3, 259], context [b, 524], prior [b, 3], stats [b, STAT_DIM], all normalised."""
        out = -self.alpha * prior + self.stats(stats)
        if hasattr(self, "phi"):
            h = self.phi(torch.cat([items, context[:, None].expand(-1, 3, -1)], -1))
            out = out + self.head(torch.cat([h, h.mean(1, keepdim=True).expand(-1, 3, -1)], -1)).squeeze(-1)
        return out


def _pool_salience(pk, rows, a, I, J, single):
    """[B, S, 3] float64 mean reader softmax over each pool (I, J, a) at clock a + 4 (step34_core.mean_attention)."""
    raw = pk.scores[rows, :, a + 4]                                                   # [B, 3, T]
    S = I.shape[-1]
    if single:
        pick = lambda index: raw.gather(2, index[:, None].expand(-1, 3, -1))
        x = torch.stack([pick(I), pick(J), raw[:, :, a:a + 1].expand(-1, -1, S)], -1)
    else:
        x = torch.stack([raw[:, :, I], raw[:, :, J], raw[:, :, a:a + 1].expand(-1, -1, S)], -1)
    e = torch.exp(x - x.max(-1, keepdim=True).values)
    return (e / e.sum(-1, keepdim=True)).mean(1)


def stage_logits(model, norm, pk, rows, a, I=None, J=None):
    """Deletion logits [B, S, 3] (candidates: older resident, newer resident, arrival a) and salience [B, S, 3].

    rows: episodes whose query is at least a + 4. Default states: every resident pair i < j < a (pk.tri[a]).
    With I, J of shape [B, 1] the single state (I, J, a) of each episode. The learned part is whatever the
    model has: ScorerV2's frame residual (phi and head), StatScorer's MLP of the pool statistics (stats), or both."""
    single = I is not None
    if not single:
        I, J = pk.tri[a]
    S = I.shape[-1]
    salience = _pool_salience(pk, rows, a, I, J, single)                              # [B, S, 3] float64
    prior = torch.log(salience.clamp_min(PRIOR_FLOOR)).to(model.alpha.dtype)
    resid = 0.0
    if hasattr(model, "phi"):
        items, context = _features(pk, rows, a)
        items = (items - norm["items_mean"]) / norm["items_std"]
        context = (context - norm["context_mean"]) / norm["context_std"]
        h = model.phi(torch.cat([items, context[:, None].expand(-1, a + 1, -1)], -1))    # [B, a + 1, W]
        if single:
            take = lambda index: h.gather(1, index[..., None].expand(-1, -1, h.shape[-1]))
            cand = torch.stack([take(I), take(J), h[:, a:a + 1].expand(-1, S, -1)], 2)
        else:
            cand = torch.stack([h[:, I], h[:, J], h[:, a:a + 1].expand(-1, S, -1)], 2)    # [B, S, 3, W]
        resid = model.head(torch.cat([cand, cand.mean(2, keepdim=True).expand(-1, -1, 3, -1)], -1)).squeeze(-1)
    if hasattr(model, "stats"):
        z = (pool_statistics(salience, J - I, a - J) - norm["stats_mean"]) / norm["stats_std"]
        resid = resid + model.stats(z.to(prior.dtype))
    return -model.alpha * prior + resid, salience


def first_max(logits):
    """Index of the largest deletion logit; ties drop the oldest candidate (dc.rollout's np.argmax)."""
    top = logits == logits.max(-1, keepdim=True).values
    return torch.where(top[..., 0], 0, torch.where(top[..., 1], 1, 2))


def by_query(pk, rows):
    """rows sorted by query, longest first, so the episodes still running at an arrival are a prefix."""
    return rows[torch.argsort(pk.q[rows], descending=True, stable=True)]


@torch.no_grad()
def continuation_values(pk, stage_costs=None, *, model=None, norm=None, chunk=64):
    """Branch cost after each deletion [episode, kept i, kept j], including an optional immediate charge.

    With no model, subsequent evictions follow the size-two reservoir of observable_update. With a model,
    subsequent actions follow its soft training policy. The current action is always forced.
    """
    values = [None, None] + [pk.loss.new_zeros(len(pk.ids), a + 1, a + 1)
                             for a in range(2, int(pk.q.max()) - 3)]
    order = by_query(pk, torch.arange(len(pk.ids), device=pk.q.device))
    for at in range(0, len(order), chunk):
        rows = order[at:at + chunk]
        W = pk.loss[rows].clone()
        qs = pk.q[rows]
        for a in range(int(qs.max()) - 4, 1, -1):
            k = int((qs >= a + 4).sum())
            live = W[:k, :a + 1, :a + 1]
            if stage_costs is not None:
                live = live + stage_costs[a][rows[:k]]
            values[a][rows[:k]] = live
            i, j = pk.tri[a]
            if model is None:
                # Accept arrival a with probability 2/(a+1), replacing either resident equally often.
                keep = (live[:, j, a] + live[:, i, a] + (a - 1) * live[:, i, j]) / (a + 1)
            else:
                logits, _ = stage_logits(model, norm, pk, rows[:k], a)
                p = logits.softmax(-1)
                keep = p[..., 0] * live[:, j, a] + p[..., 1] * live[:, i, a] + p[..., 2] * live[:, i, j]
            W[:k, i, j] = keep
    return values


def risk(model, norm, pk, rows, hard=False, rule=None, stage_costs=None, credit=None):
    """Exact expected loss for each episode in `rows` (sorted by by_query).

    hard=False: the stochastic policy softmax(deletion logits), differentiable (the training objective).
    hard=True: the greedy policy, optionally after `rule` has rewritten the logits.
    Optional stage_costs[a][e,i,j] charges the retained pair after arrival a, in addition to pk.loss at q.
    With fixed branch costs in credit, the forward value still measures the model's own forecast risk.
    The actor update uses the supplied cost-to-go for each local action and the model's own prefix weights.
    """
    n = pk.q[rows] - 3
    W = pk.loss[rows]
    for a in range(int(n.max()) - 1, 1, -1):
        k = int((n - 1 >= a).sum())
        logits, salience = stage_logits(model, norm, pk, rows[:k], a)
        if rule is not None:
            logits = rule(logits, salience)
        pi = torch.nn.functional.one_hot(first_max(logits), 3).to(W.dtype) if hard else torch.softmax(logits, -1)
        I, J = pk.tri[a]
        live = W[:k, :a + 1, :a + 1]
        if stage_costs is not None:
            live = live + stage_costs[a][rows[:k]]
        prefix = pi if credit is None else pi.detach()
        value = prefix[..., 0] * live[:, J, a] + prefix[..., 1] * live[:, I, a] + prefix[..., 2] * live[:, I, J]
        if credit is not None:
            fixed = credit[a][rows[:k]]
            costs = torch.stack((fixed[:, J, a], fixed[:, I, a], fixed[:, I, J]), -1)
            # Forward zero. Its derivative is sum_e Q_ref(s,e) * grad pi(e|s) at this decision.
            value = value + ((pi - pi.detach()) * costs).sum(-1)
        W = W.clone()
        W[:k, I, J] = value
    return W[:, 0, 1]


@torch.inference_mode()
def greedy(model, norm, pk, rule=None, chunk=512, return_history=False):
    """Final kept pair [E, 2], or pairs after each eviction [E, clock, 2] with -1 at inactive clocks."""
    model.eval()
    out = np.zeros((len(pk.ids), 2), np.int64)
    if return_history:
        history = np.full((len(pk.ids), int(pk.q.max()) + 1, 2), -1, dtype=np.int64)
    order = by_query(pk, torch.arange(len(pk.ids), device=pk.q.device))
    for at in range(0, len(order), chunk):
        rows = order[at:at + chunk]
        n = pk.q[rows] - 3
        i = torch.zeros(len(rows), dtype=torch.long, device=rows.device)
        j = torch.ones_like(i)
        for a in range(2, int(n.max())):
            k = int((n - 1 >= a).sum())
            logits, salience = stage_logits(model, norm, pk, rows[:k], a, i[:k, None], j[:k, None])
            if rule is not None:
                logits = rule(logits, salience)
            drop = first_max(logits[:, 0])
            arrival = torch.full_like(drop, a)
            i[:k], j[:k] = (torch.where(drop == 0, j[:k], i[:k]),
                            torch.where(drop == 2, j[:k], arrival))
            if return_history:
                history[rows[:k].cpu().numpy(), a + 4] = torch.stack([i[:k], j[:k]], 1).cpu().numpy()
        out[rows.cpu().numpy()] = torch.stack([i, j], 1).cpu().numpy()
    return history if return_history else out


@torch.inference_mode()
def mean_risk(model, norm, pk, hard=False, rule=None, chunk=256):
    """[E] exact per-episode risk over the whole pack, in pack order."""
    model.eval()
    out = torch.zeros(len(pk.ids), dtype=pk.loss.dtype, device=pk.q.device)
    order = by_query(pk, torch.arange(len(pk.ids), device=pk.q.device))
    for at in range(0, len(order), chunk):
        rows = order[at:at + chunk]
        out[rows] = risk(model, norm, pk, rows, hard=hard, rule=rule)
    return out.cpu().numpy()


@torch.inference_mode()
def single_state_logits(assets, ep, clock, pool, model, norm, device):
    """Deletion logits [3] of one state from dc.observe and the scorer's own forward (check only)."""
    x, c, prior = dc.observe(assets, ep, clock, pool)
    x, c = dc.normalize(norm, x[None], c[None])
    inputs = [torch.as_tensor(x, device=device), torch.as_tensor(c, device=device), torch.as_tensor(prior[None], device=device)]
    if hasattr(model, "stats"):
        z = (pool_statistics_reference(dc.salience(assets, ep, clock, pool), pool) - norm["stats_mean"]) / norm["stats_std"]
        inputs.append(torch.as_tensor(z[None].astype(np.float32), device=device))
    return model(*inputs)[0]


@torch.inference_mode()
def reference_rollout(assets, episodes, model, norm, device):
    """Final kept pair of the greedy policy by single-state replay (check only; dc.rollout for any of the scorers)."""
    model.eval()
    out = []
    for ep in episodes:
        kept = [0, 1]
        for clock in range(6, ep["rec"]["query"] + 1):
            pool = kept + [clock - 4]
            drop = int(first_max(single_state_logits(assets, ep, clock, tuple(pool), model, norm, device)[None])[0])
            kept = [t for d, t in enumerate(pool) if d != drop]
        out.append(kept)
    return out


@torch.inference_mode()
def brute_force(assets, ep, table, model, norm, device):
    """Expected final loss of the soft policy on one episode, by recursion over states with dc.observe (check only)."""
    q, mean, memo = ep["rec"]["query"], np.asarray(table, np.float64).mean(0), {}
    model.eval()

    def value(clock, kept):
        if clock > q:
            return float(mean[kept[0], kept[1]])
        key = (clock, kept)
        if key not in memo:
            pool = kept + (clock - 4,)
            logits = single_state_logits(assets, ep, clock, pool, model, norm, device).double()
            pi = torch.softmax(logits, -1).cpu().numpy()
            memo[key] = sum(pi[e] * value(clock + 1, tuple(t for d, t in enumerate(pool) if d != e)) for e in range(3))
        return memo[key]

    return value(6, (0, 1))


def salient_rule(threshold):
    """Hand rule from observable salience only: when all three candidates are salient (mean reader softmax of
    each at least `threshold`), drop the middle one in time, which keeps the widest pair; otherwise the
    attention policy's choice. Apply to the logits of an untrained ScorerV2 (alpha * -log salience)."""
    def rule(logits, salience):
        middle = torch.zeros_like(logits)
        middle[..., 1] = 1.0
        return torch.where((salience.min(-1, keepdim=True).values >= threshold), middle, logits)
    return rule


def prior_model(alpha, width, device):
    model = dc.ScorerV2(width).to(device)
    with torch.no_grad():
        model.alpha.fill_(float(alpha))
    return model.eval()


def calibrate_alpha(pk, device, grid=(1, 2, 4, 8, 16), tolerance=1.10):
    """Smallest prior sharpness whose soft attention policy is within `tolerance` of the greedy one on the pack.

    The untrained scorer deletes candidate e with probability proportional to salience_e ** -alpha. At alpha = 1
    that policy deletes at random often enough to be far worse than the attention policy it should start from."""
    norm = tensor_norm(dc.identity_norm(), device)
    greedy_risk = float(mean_risk(prior_model(1.0, 8, device), norm, pk, hard=True).mean())
    record, chosen = {}, None
    for alpha in grid:
        record[str(alpha)] = float(mean_risk(prior_model(alpha, 8, device), norm, pk).mean()) / greedy_risk
        if chosen is None and record[str(alpha)] <= tolerance:
            chosen = alpha
    return float(grid[-1] if chosen is None else chosen), {"greedy_attention": greedy_risk, "soft_over_greedy": record}


def train(pk_fit, pk_dev, dev_loss, seed, device, alpha, scale, epochs=50, batch=64, lr=1e-3, weight_decay=0.01,
          width=256, log=print, make=None, stage_costs=None, credit=None):
    """Minimise the exact soft risk on the fit episodes.

    dev_loss(kept [E, 2]) -> mean(+3, +6) position loss of the greedy policy on the dev episodes (table lookups).
    make() builds the scorer (default ScorerV2(width)). Returns (norm, final, best, history): numpy input
    normalisation, the weights after the last step (primary), the weights with the lowest dev loss (step 0
    included; secondary) and one record per epoch."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = dc.ScorerV2(width) if make is None else make()
    norm_np = fit_normalization(pk_fit, stats=hasattr(model, "stats"))
    norm = tensor_norm(norm_np, device)
    model = model.to(device)
    with torch.no_grad():
        model.alpha.fill_(float(alpha))
    decayed = [p for name, p in model.named_parameters() if name != "alpha"]
    opt = torch.optim.AdamW([{"params": decayed, "weight_decay": weight_decay},
                             {"params": [model.alpha], "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    E = len(pk_fit.ids)
    per_epoch = math.ceil(E / batch)
    steps = epochs * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: dc.schedule(s, steps))
    rng = np.random.default_rng(seed)
    snapshot = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history, best = [], None

    def evaluate(epoch, fit_soft):
        nonlocal best
        dev = float(dev_loss(greedy(model, norm, pk_dev)))
        dev_soft = float(mean_risk(model, norm, pk_dev).mean())
        history.append({"epoch": epoch, "step": epoch * per_epoch, "fit_soft": fit_soft, "dev_soft": dev_soft,
                        "dev_greedy": dev, "alpha": float(model.alpha)})
        log(f"epoch {epoch:3d} fit soft {fit_soft if fit_soft is None else round(fit_soft, 6)} dev soft {dev_soft:.6f} "
            f"dev greedy {dev:.6f} alpha {float(model.alpha):.3f}")
        if best is None or dev < best[0]:
            best = (dev, epoch, snapshot())

    evaluate(0, None)
    for epoch in range(1, epochs + 1):
        model.train()
        order, total = rng.permutation(E), 0.0
        for at in range(0, E, batch):
            rows = by_query(pk_fit, torch.as_tensor(order[at:at + batch], device=device))
            value = risk(model, norm, pk_fit, rows, stage_costs=stage_costs, credit=credit)
            loss = value.mean() / scale
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(value.sum())
        evaluate(epoch, total / E)
    final = snapshot()
    return norm_np, final, {"dev": best[0], "epoch": best[1], "state": best[2]}, history


def load_state(state, width, device, make=None):
    model = (dc.ScorerV2(width) if make is None else make()).to(device)
    model.load_state_dict(state)
    return model.eval()
