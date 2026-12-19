"""Train two-slot selectors from a frozen world model's terminal forecasts."""
from collections.abc import Callable
from itertools import combinations

import numpy as np


def _numeric(values, shape, name):
    x = np.asarray(values)
    if x.dtype.kind not in "iuf" or x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite numeric {name} of shape {shape}")
    return x


class Forecasts:
    """One split of N streams, each with T eligible items and H forecast horizons.

    The caller excludes recent context from the candidate axis. The world model
    still conditions on that context, the retained pair and any known actions.
    Supply forecasts[N,T,T,H,Dout] (only i < j is read), or a deterministic
    callable forecasts(i,j) returning [N,H,Dout] for the entire split. Observed
    outcomes and optional full-history forecasts have shape [N,H,Dout].
    """

    def __init__(self, features: np.ndarray,
                 forecasts: np.ndarray | Callable[[int, int], np.ndarray],
                 observed: np.ndarray, *, full=None, symbols=None, alphabet_size=None):
        x = np.asarray(features)
        if x.ndim != 3 or not x.size or x.shape[1] < 3:
            raise ValueError("Expected nonempty features [N,T,D] with T >= 3")
        self.features = _numeric(x, x.shape, "features").astype(np.float32, copy=False)
        n, length, _ = x.shape
        y = np.asarray(observed)
        if y.ndim != 3 or y.shape[0] != n or not y.size:
            raise ValueError("Expected nonempty observed future [N,H,Dout]")
        self.observed = _numeric(y, y.shape, "observed future")
        self.full = None if full is None else _numeric(full, y.shape, "full-history forecast")
        if not callable(forecasts):
            forecasts = np.asarray(forecasts)
            if forecasts.shape != (n, length, length, *y.shape[1:]) or forecasts.dtype.kind not in "iuf":
                raise ValueError("Expected forecasts [N,T,T,H,Dout] or a pair callback")
        self._forecasts = forecasts
        self._symbols = None
        if symbols is not None:
            s = np.asarray(symbols)
            if s.shape != (n, length) or s.dtype.kind not in "iu" or np.any(s < 0):
                raise ValueError("Expected nonnegative integer symbols [N,T]")
            self._symbols = s
            if alphabet_size is None:
                alphabet_size = int(s.max()) + 1
            size = np.asarray(alphabet_size)
            if size.ndim != 0 or size.dtype.kind not in "iu" or int(s.max()) >= int(size):
                raise ValueError("Expected every symbol to be below alphabet_size")
            self.alphabet_size = int(size)
        elif alphabet_size is not None:
            raise ValueError("Specify symbols when setting alphabet_size")

    @property
    def symbols(self) -> np.ndarray:
        if self._symbols is None:
            raise ValueError("Value fitting requires a train-derived symbol for each eligible item")
        return self._symbols

    def _pair(self, i, j):
        src = self._forecasts
        q = src(i, j) if callable(src) else src[:, i, j]
        return _numeric(q, self.observed.shape, f"pair forecasts ({i}, {j})")

    def costs(self, objective: str) -> np.ndarray:
        """Each entry is mean squared error over horizons and output coordinates."""
        if objective not in ("mse", "imitation"):
            raise ValueError("Expected mse or imitation")
        target = self.observed if objective == "mse" else self.full
        if target is None:
            raise ValueError("Imitation requires a full-history forecast")
        n, length, _ = self.features.shape
        table = np.zeros((n, length, length), dtype=np.float64)
        for i, j in combinations(range(length), 2):
            error = np.subtract(self._pair(i, j), target, dtype=np.float64)
            table[:, i, j] = np.square(error).mean(axis=(1, 2))
        return table

    def measure(self, ids) -> dict:
        """Score chronological [N,2] or shared [2] choices against the observed future."""
        n, length, _ = self.features.shape
        pairs = np.asarray(ids)
        if pairs.shape == (2,):
            pairs = np.broadcast_to(pairs, (n, 2))
        if (pairs.shape != (n, 2) or pairs.dtype.kind not in "iu" or np.any(pairs < 0)
                or np.any(pairs >= length) or np.any(pairs[:, 0] >= pairs[:, 1])):
            raise ValueError("Expected chronological pairs 0 <= i < j < T")
        q = np.empty_like(self.observed, dtype=np.float64)
        for i, j in np.unique(pairs, axis=0):
            rows = (pairs[:, 0] == i) & (pairs[:, 1] == j)
            q[rows] = self._pair(int(i), int(j))[rows]
        by_horizon = np.square(q - self.observed).mean(-1)
        scores = dict(mse=by_horizon.mean(-1), mse_by_horizon=by_horizon)
        if self.full is not None:
            scores["imitation"] = np.square(q - self.full).mean((1, 2))
        return scores
