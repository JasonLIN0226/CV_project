"""One episode per stream. Context belongs to the current write only."""

from dataclasses import dataclass
from itertools import combinations
import math
from operator import index

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Record:
    time: int
    value: Tensor | None
    score: float | None


class Stream:
    """On overflow evict(pool, count, **context) returns one position to remove.

    pool contains chronological Record objects including the new arrival.
    count is the one-based arrival count, independent of timestamp gaps.
    Optional score(value, **context) is computed once for each admitted record.
    """

    def __init__(self, budget, evict, *, score=None, stride=1, phase=0):
        self.budget = index(budget)
        self.stride, self.phase = index(stride), index(phase)
        if self.budget < 1 or self.stride < 1 or not 0 <= self.phase < self.stride:
            raise ValueError("Expected positive budget, stride and 0 <= phase < stride")
        self.evict, self.score = evict, score
        self.records = ()
        self.count = 0
        self._last = -1

    @property
    def indices(self):
        return tuple(item.time for item in self.records)

    @torch.no_grad()
    def write(self, time, value=None, **context):
        """Consume an eligible record, optionally with one feature vector."""
        time = index(time)
        if time <= self._last:
            raise ValueError("Times must be nonnegative and strictly increasing")
        if time % self.stride != self.phase:
            self._last = time
            return self.indices
        if value is not None:
            if not isinstance(value, Tensor) or value.ndim != 1 or not torch.isfinite(value).all():
                raise ValueError("Expected a finite feature vector")
            value = value.detach().clone()
        score = None
        if self.score is not None:
            score = float(self.score(value, **context))
            if not math.isfinite(score):
                raise ValueError("Expected a finite score")
        pool = self.records + (Record(time, value, score),)
        if len(pool) > self.budget:
            drop = index(self.evict(pool, self.count + 1, **context))
            if not 0 <= drop < len(pool):
                raise ValueError("Invalid eviction position")
            pool = pool[:drop] + pool[drop + 1 :]
        self.records = pool
        self._last = time
        self.count += 1
        return self.indices


def fifo(budget):
    return Stream(budget, lambda pool, n, **ctx: 0)


def weaver(budget=2, *, stride=5, phase=0):
    """WEAVER-style fixed-phase sparse FIFO over absolute frame times."""
    return Stream(budget, lambda pool, n, **ctx: 0, stride=stride, phase=phase)


def weaver_sparse(eligible_frames, *, budget=2, stride=5, phase=0):
    selector = weaver(budget, stride=stride, phase=phase)
    for t in eligible_frames:
        selector.write(t)
    return list(selector.indices)


def reservoir(budget, *, seed):
    rng = np.random.default_rng(seed)

    def evict(pool, n, **ctx):
        return min(budget, int(rng.integers(n)))

    return Stream(budget, evict)


def write_once(budget, score):
    """Keep the highest arrival scores. Break ties by evicting the oldest."""

    def evict(pool, n, **ctx):
        return min(range(len(pool)), key=lambda i: pool[i].score)

    return Stream(budget, evict, score=score)


def rescore(budget, scores):
    """Use a causal callback returning one keep score per record on overflow."""

    def evict(pool, n, **ctx):
        s = torch.as_tensor(scores(pool, **ctx))
        if s.shape != (len(pool),) or not torch.isfinite(s).all():
            raise ValueError("Expected one finite score per candidate")
        return int(s.argmin())

    return Stream(budget, evict)


def _best_subset(pool, score):
    def key(i):
        kept = pool[:i] + pool[i + 1 :]
        return score(kept), tuple(r.time for r in kept)

    return max(range(len(pool)), key=key)


def temporal_buckets(budget, *, recent_width):
    if index(recent_width) < 1:
        raise ValueError("Expected a positive recent width")

    def evict(pool, n, *, clock):
        if clock < pool[-1].time:
            raise ValueError("The clock must include the latest arrival")

        def score(kept):
            ages = [clock - r.time for r in kept]
            bins = {math.floor(math.log2(max(1, a / recent_width))) for a in ages}
            return len(bins), max(ages) - min(ages), sum(r.time for r in kept)

        return _best_subset(pool, score)

    return Stream(budget, evict)


def diversity(budget):
    """Maximize total pairwise distance including a current anchor."""

    def evict(pool, n, *, anchor):
        def score(kept):
            vectors = [anchor] + [r.value for r in kept]
            return float(sum(torch.linalg.vector_norm(a - b) for a, b in combinations(vectors, 2)))

        return _best_subset(pool, score)

    return Stream(budget, evict)
