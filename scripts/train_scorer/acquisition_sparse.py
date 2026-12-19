"""On-policy PushT rollouts with frozen A6 forecasts only at visited memories."""
import torch

from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import optimization_pusht as B

F = A.F
INPUTS = {"p", "q", "actions"}
COUNTS = ("updates", "paths", "active_decisions", "sampled_queries", "reader_calls",
          "base_calls", "adapter_batches", "base_batches", "selector_calls", "selector_batches")


def reinforce(logp, weighted):
    """Cost gradient, undiscounted risk per path, detached sampled log probabilities."""
    paths = logp.shape[-1]
    if paths < 2 or logp.shape != weighted.shape:
        raise ValueError("Expected aligned clocks, episodes and at least two independent paths")
    returns = weighted.detach().flip(0).cumsum(0).flip(0)
    baseline = (returns.sum(-1, keepdim=True) - returns) / (paths - 1)
    return (logp * (returns - baseline)).sum(0).mean(-1), returns[0], logp.detach()


class SparseBatch:
    """No pair tables. All state and forecasts are scoped to one minibatch.

    Use a CPU row permutation and a device tape [steps, batch, paths]. Only the
    selector receives gradients. Its inputs omit the action plan seen by the
    reader. Counters count single-example calls separately from forward batches.
    """

    def __init__(self, d, y, b, base, adapter, *, deduplicate=True, mixed=True, chunk=8192):
        if set(d) != INPUTS or set(y) != {"y", "squared"}:
            raise ValueError("Separate sanitized inputs from observed-future query targets")
        self.device = d["q"].device
        self.stops = d["q"].detach().to("cpu", dtype=torch.long)
        if not len(self.stops) or self.stops.min() < F.FIRST or chunk <= 0:
            raise ValueError("Expected at least one decision per episode and a positive chunk size")
        last = int(self.stops.max())
        self.steps = last - F.FIRST + 1
        self.width = last - A.R + 1
        if (d["p"].size(1) <= last or d["actions"].size(1) < last + max(A.HORIZONS)
                or y["y"].size(1) <= last or y["squared"].shape != y["y"].shape[:-1]
                or any(v.size(0) != len(self.stops) or v.device != self.device
                       for v in (*d.values(), *y.values()))):
            raise ValueError("Mismatched episode, query, action plan or device")
        self.d, self.y, self.b = d, y, b
        self.base, self.adapter = base, adapter
        self.deduplicate, self.mixed, self.chunk = deduplicate, mixed, chunk
        self.reset_counts()

    def reset_counts(self):
        self.counts = dict.fromkeys(COUNTS, 0)

    def _rollout(self, model, rows, tape, forced):
        rows = rows.detach().to("cpu", dtype=torch.long)
        if rows.ndim != 1 or not len(rows):
            raise ValueError("Expected nonempty row vector")
        greedy = tape is None
        if not greedy and (tape.ndim != 3 or tape.shape[:2] != (self.steps, len(rows))
                           or tape.size(2) < 2 or tape.device != self.device
                           or (forced is not None and forced.shape != tape.shape)):
            raise ValueError("Expected a device tape [steps, batch, paths >= 2]")
        paths = 1 if greedy else tape.size(2)
        lengths = self.stops.index_select(0, rows) - F.FIRST + 1
        order = lengths.argsort(descending=True, stable=True)
        active = torch.arange(self.steps)[:, None] < lengths[order][None]
        sizes = active.sum(1).tolist()
        step, slot = active.nonzero(as_tuple=True)
        indices = order[slot]
        positions = (step * len(rows) + indices).to(self.device, non_blocking=True)
        sorted_rows = rows[order].to(self.device, non_blocking=True)
        streams = sorted_rows[:, None].expand(-1, paths).reshape(-1)
        if not greedy:
            perm = order.to(self.device, non_blocking=True)
            draws = (tape if forced is None else forced).index_select(1, perm)
        memory = torch.arange(2, device=self.device).expand(len(streams), -1)
        logs, records = [], []
        for k, n in enumerate(sizes):
            if not n:
                break
            r = streams[:n*paths]
            clock = torch.full_like(r, F.FIRST + k)
            pool = torch.cat((memory[:len(r)], clock[:, None] - A.R), 1)
            scores = model(A.features(self.d, r, clock, pool))
            if greedy:
                action = scores.argmax(-1)
            else:
                logp = scores.log_softmax(-1)
                if forced is None:
                    cdf = logp.detach().exp()[:, :2].cumsum(-1)
                    action = (draws[k, :n].reshape(-1, 1) >= cdf).long().sum(-1)
                else:
                    action = draws[k, :n].reshape(-1)
                logs.append(logp.gather(1, action[:, None]).view(n, paths))
            keep = torch.stack(((action == 0).long(), 2 - (action == 2).long()), -1)
            memory = pool.gather(1, keep)
            records.append(memory.view(n, paths, 2))
        total = len(step) * paths
        counts = dict.fromkeys(COUNTS, 0)
        counts.update(paths=len(streams), active_decisions=total, selector_calls=total,
                      selector_batches=len(records), updates=int(not greedy))
        memories = torch.cat(records)
        if not greedy and not self.mixed:
            final = (step == lengths[indices] - 1).nonzero().flatten()
            sampled = final.to(self.device, non_blocking=True)
            query_step, query_idx = step[final], indices[final]
            selected = memories.index_select(0, sampled)
            selected_pos = positions.index_select(0, sampled)
        else:
            query_step, query_idx = step, indices
            selected, selected_pos = memories, positions
        prices = self._price(rows[query_idx], query_step, selected, counts)
        for name, count in counts.items():
            self.counts[name] += count
        size = self.steps * len(rows)
        if greedy:
            loss = prices.new_zeros(size, len(A.HORIZONS)).index_copy_(0, positions, prices[:, 0])
            history = memories.new_full((size, 2), -1).index_copy_(0, positions, memories[:, 0])
            return (loss.view(self.steps, len(rows), -1).transpose(0, 1),
                    history.view(self.steps, len(rows), 2).transpose(0, 1), counts)
        weight = B.weights(self.stops[rows[query_idx]], query_step + F.FIRST, self.mixed)
        weighted = prices.mean(-1) * weight.to(self.device, non_blocking=True)[:, None]
        costs = weighted.new_zeros(size, paths).index_copy_(0, selected_pos, weighted)
        logp = logs[0].new_zeros(size, paths).index_copy_(0, positions, torch.cat(logs))
        return reinforce(logp.view(self.steps, len(rows), paths), costs.view(self.steps, len(rows), paths))

    @torch.no_grad()
    def _price(self, rows, step, memory, counts):
        """Exact keys use episode id, clock and both chronological slot indices."""
        paths = memory.size(1)
        queries, inverse = torch.unique(rows * self.steps + step, return_inverse=True)
        queries = queries.to(self.device, non_blocking=True)
        episode, clock = queries // self.steps, queries % self.steps + F.FIRST
        ctx = A.context(self.d, episode, clock)
        base = torch.cat([self.base(part) for part in ctx.split(self.chunk)])
        counts["base_calls"] = len(queries)
        counts["base_batches"] = (len(queries) + self.chunk - 1) // self.chunk
        address = inverse.to(self.device, non_blocking=True)[:, None].expand(-1, paths).reshape(-1)
        slots = memory.reshape(-1, 2)
        counts["sampled_queries"] = len(slots)
        if self.deduplicate:
            keys = (address * self.width + slots[:, 0]) * self.width + slots[:, 1]
            unique, fanout = torch.unique(keys, return_inverse=True)
            address = unique // (self.width ** 2)
            slots = torch.stack((unique // self.width % self.width, unique % self.width), 1)
        counts["reader_calls"] = len(address)
        parts = []
        for addr, pair in zip(address.split(self.chunk), slots.split(self.chunk)):
            r, t = episode[addr], clock[addr]
            mask = torch.ones_like(pair, dtype=torch.bool)
            info = A.slots(self.d, r, t, pair, mask)
            coeff = base[addr] + self.adapter(ctx[addr], info, mask)
            parts.append(A.mse(coeff, self.y["y"][r, t], self.y["squared"][r, t], self.b))
        counts["adapter_batches"] = len(parts)
        prices = torch.cat(parts)
        if self.deduplicate:
            prices = prices.index_select(0, fanout)
        return prices.view(len(rows), paths, len(A.HORIZONS))

    def estimate(self, model, rows, tape, forced=None):
        """Score-function surrogate [B], sampled risk [B,P], active log probabilities [T,B,P]."""
        return self._rollout(model, rows, tape, forced)

    def loss(self, model, rows, tape):
        objective, risk, _ = self.estimate(model, rows, tape)
        return risk.mean(1) + (objective - objective.detach())

    @torch.no_grad()
    def greedy(self, model, rows):
        """All active clocks, with zero loss and -1 slot sentinels after the stop."""
        return self._rollout(model, rows, None, None)
