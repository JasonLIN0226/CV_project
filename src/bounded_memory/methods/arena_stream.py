"""Bounded PrediMem keyframes for a single RoboMemArena planner worker.

Each slot holds a timestamped pair of camera images. Charge all labelled
historical candidates, even those hidden by merging. Recent labels occupy
at most n_recent additional slots. Only a submitted query snapshot is
in flight. Episode logs, queues and any state inside a hook are external.

Pass the frames of the worker's actual input window to begin(), then pass
the parsed 1-based keyframe_positions to commit(). Never rebuild a bank from
the native J_hist or frame stores. A missed queue entry makes no write.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from numbers import Integral
from threading import Lock
from typing import Any


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    index: int
    main: Any
    wrist: Any | None
    votes: int = 0


@dataclass(frozen=True, slots=True)
class Query:
    step_idx: int
    memory: tuple[Frame, ...]
    recent: tuple[Frame, ...]

    def planner_inputs(self) -> tuple[list, list, list, list]:
        """Arguments for FullVlm26MemoryPlanner._build_messages, in native order."""
        return ([f.main for f in self.memory], [f.wrist for f in self.memory],
                [f.main for f in self.recent], [f.wrist for f in self.recent])


@dataclass(frozen=True, slots=True)
class Overflow:
    step_idx: int
    candidates: tuple[Frame, ...]
    recent: tuple[Frame, ...]


@dataclass(frozen=True, slots=True)
class Decision:
    incoming: int
    dropped: int

    @property
    def rejected(self) -> bool:
        return self.dropped == self.incoming


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _representatives(frames: tuple[Frame, ...], distance: int) -> list[Frame]:
    """Native temporal clustering with repeated nominations as median weights."""
    selected = []
    start = 0
    for end in range(1, len(frames) + 1):
        if end < len(frames) and frames[end].index - frames[end - 1].index <= distance:
            continue
        cluster = frames[start:end]
        rank = sum(f.votes for f in cluster) // 2
        for frame in cluster:
            rank -= frame.votes
            if rank < 0:
                selected.append(frame)
                break
        start = end
    return selected


class ArenaStream:
    """A bounded archive with delayed admission and independent prompt limit.

    At overflow, evict(pool) returns a zero-based position among the archived
    frames in time order followed by the arrival. Returning budget rejects
    the arrival. The default drops the oldest. Treat payloads as read-only.
    k_max=0 reads all eligible representatives, up to budget.

    The native cluster median can change after arbitrarily many later votes.
    While no candidate is lost, the reads match the native implementation.
    After overflow the same merge acts only on surviving candidates.
    """

    def __init__(self, budget: int, *, k_max: int = 0, n_recent: int = 5, d_merge: int = 6,
                 evict: Callable[[Overflow], int] | None = None) -> None:
        self.budget = _integer(budget, "budget")
        self.k_max = _integer(k_max, "k_max")
        self.n_recent = _integer(n_recent, "n_recent")
        self.d_merge = _integer(d_merge, "d_merge")
        if min(self.budget, self.k_max, self.d_merge) < 0 or self.n_recent < 1:
            raise ValueError("Require nonnegative caps and distance and a positive recent window")
        self.evict = evict
        self._lock = Lock()
        self.reset()

    def reset(self) -> None:
        """Start a fresh episode and invalidate any unfinished response."""
        with self._lock:
            self._step = -1
            self._start: int | None = None
            self._history: tuple[Frame, ...] = ()
            self._pending: tuple[Frame, ...] = ()
            self._active: Query | None = None

    @property
    def stored_indices(self) -> tuple[int, ...]:
        return tuple(f.index for f in self._history)

    @property
    def pending_indices(self) -> tuple[int, ...]:
        return tuple(f.index for f in self._pending)

    def _read(self) -> tuple[Frame, ...]:
        # PrediMem excludes the recent window *after* taking cluster medians.
        merged = _representatives(self._history + self._pending, self.d_merge)
        historical = [f for f in merged if self._start is not None and f.index < self._start]
        return tuple(historical[-self.k_max:] if self.k_max else historical)

    @property
    def read_indices(self) -> tuple[int, ...]:
        return tuple(f.index for f in self._read())

    def begin(self, step_idx: int, context: Sequence[tuple[Any, Any | None]]) -> Query:
        """Snapshot a worker request. Wait frames can have negative indices."""
        step = _integer(step_idx, "step_idx")
        with self._lock:
            if self._active is not None:
                raise RuntimeError("Commit or cancel the active query before beginning another")
            if step < 0 or not 1 <= len(context) <= self.n_recent:
                raise ValueError("Invalid worker timestamp or recent window length")
            start = step - len(context) + 1
            if step < self._step or (self._start is not None and start < self._start):
                raise ValueError("Worker timestamps and window starts must not move backwards")
            recent = tuple(Frame(start + i, deepcopy(main), deepcopy(wrist))
                           for i, (main, wrist) in enumerate(context))
            self._active = Query(step, self._read(), recent)
            return self._active

    def cancel(self, query: Query) -> None:
        with self._lock:
            if self._active is None or self._active is not query:
                raise RuntimeError("Stale or foreign worker response")
            self._active = None

    def commit(self, query: Query, keyframe_positions: Sequence[int]) -> tuple[Decision, ...]:
        """Commit one parsed response. Invalid responses leave the bank unchanged."""
        with self._lock:
            if self._active is None or self._active is not query:
                raise RuntimeError("Stale or foreign worker response")
            start = query.recent[0].index
            votes = Counter({f.index: f.votes for f in self._pending if f.index >= start})
            for pos in keyframe_positions:
                p = _integer(pos, "keyframe position")
                if not 1 <= p <= len(query.recent):
                    raise IndexError("Parsed position lies outside the submitted window")
                votes[start + p - 1] += 1
            pending = tuple(replace(f, votes=votes[f.index]) for f in query.recent
                            if self.budget and votes[f.index])
            history = list(self._history)
            decisions = []
            for incoming in self._pending:
                if incoming.index >= start:
                    break
                history.append(incoming)
                if len(history) > self.budget:
                    pool = Overflow(query.step_idx, tuple(history), query.recent)
                    drop = 0 if self.evict is None else _integer(self.evict(pool), "drop position")
                    if not 0 <= drop < len(history):
                        raise IndexError("Drop position outside the candidate pool")
                    decisions.append(Decision(incoming.index, history.pop(drop).index))
            self._step, self._start = query.step_idx, start
            self._history, self._pending = tuple(history), pending
            self._active = None
            return tuple(decisions)
