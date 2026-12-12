"""WEAVER-style sparse frame sampling under the project's two-slot budget."""
from collections import deque
from collections.abc import Iterable
from operator import index


STRIDE = 5
PHASE = 0
SLOTS = 2


def weaver_sparse(eligible_frames: Iterable[int]) -> list[int]:
    """Take departures from recent memory in increasing, zero-based video time.

    Start empty. Each multiple of five enters an old slot, evicting the oldest
    resident when full. The result can contain zero or one frame during warmup.
    """
    kept = deque(maxlen=SLOTS)
    previous = -1
    for frame in eligible_frames:
        frame = index(frame)
        if frame <= previous:
            raise ValueError("Eligible video frame indices must be nonnegative and strictly increasing")
        previous = frame
        if frame % STRIDE == PHASE:
            kept.append(frame)
    return list(kept)
