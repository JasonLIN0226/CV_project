"""Finite-horizon fitted costs for a pair of retained categorical observations."""

from dataclasses import dataclass

import numpy as np


# Entry i lists the ordered survivors after evicting slot i.
SURVIVORS = np.array([[1, 2], [0, 2], [0, 1]])


def _validate_symbols(symbols, alphabet):
    x = np.asarray(symbols)
    if x.dtype.kind not in "iu" or x.size == 0 or x.min() < 0 or x.max() >= alphabet:
        raise ValueError("Symbols must be integers in [0, alphabet)")
    return x.astype(np.int64, copy=False)


@dataclass(frozen=True)
class ValuePolicy:
    """Only the two surviving records and public clock are needed between writes."""

    values: np.ndarray

    def __post_init__(self):
        v = self.values
        if v.ndim != 3 or v.shape[1] != v.shape[2] or min(v.shape) < 1 or not np.isfinite(v).all():
            raise ValueError("Expected a finite [steps - 2, symbols, symbols] value table")

    def write(self, pool, step):
        """Return the two surviving slot numbers. A tie drops the oldest tied slot."""
        x = _validate_symbols(pool, self.values.shape[1])
        if x.shape[-1] != 3 or not 2 <= step < len(self.values) + 2:
            raise ValueError("Each write needs two old records, one incoming record and a valid clock")
        pairs = x[..., SURVIVORS]
        costs = self.values[step - 2, pairs[..., 0], pairs[..., 1]]
        return SURVIVORS[costs.argmin(-1)]

    def select(self, symbols):
        """Return chronological indices for a batch of streams, without decoding targets."""
        x = _validate_symbols(symbols, self.values.shape[1])
        if x.ndim != 2 or not 2 <= x.shape[1] <= len(self.values) + 2:
            raise ValueError("Expected a batch of streams within the fitted horizon")
        ids = np.tile(np.arange(2), (len(x), 1))
        for step in range(2, x.shape[1]):
            pool = np.column_stack((ids, np.full(len(x), step)))
            keep = self.write(np.take_along_axis(x, pool, 1), step)
            ids = np.take_along_axis(pool, keep, 1)
        return ids


def _backup(scores, returns, penalty):
    if penalty == 0:
        return np.take_along_axis(returns, scores.argmin(-1, keepdims=True), -1)[..., 0]
    logits = -(scores - scores.min(-1, keepdims=True)) / penalty
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    return (np.exp(logp) * (returns + penalty * (logp + np.log(3)))).sum(-1)


def fit(symbols, costs, *, alphabet=None, continuation="greedy", kl_fraction=0.0):
    """Fit from all legal terminal pairs. Costs have shape [N,T,T], using only i < j.

    For each feasible pair and clock, regress its eventual cost onto its two symbols.
    Use the policy chosen from those estimates to propagate each stream's realized
    cost one step earlier. Never minimize the per-stream realized labels directly.
    The fixed control treats each candidate pair as final. Soft backups include
    KL to uniform, scaled by the training cost standard deviation.
    """
    x, c = np.asarray(symbols), np.asarray(costs)
    if x.ndim != 2 or not x.size or x.shape[1] < 3 or c.shape != (*x.shape, x.shape[1]):
        raise ValueError("Expected symbols [N,T] and pair costs [N,T,T] with T >= 3")
    if continuation not in ("greedy", "fixed", "soft"):
        raise ValueError("Unknown continuation")
    if not np.isfinite(kl_fraction) or kl_fraction < 0 or (continuation == "soft") != (kl_fraction > 0):
        raise ValueError("Use a positive KL fraction only for soft backups")
    if alphabet is None:
        alphabet = int(x.max()) + 1
    if not isinstance(alphabet, int) or alphabet < 1:
        raise ValueError("Expected positive alphabet size")
    x = _validate_symbols(x, alphabet)
    length = x.shape[1]
    i, j = np.triu_indices(length, 1)
    valid = c[:, i, j]
    if not np.isfinite(valid).all():
        raise ValueError("Nonfinite terminal cost")
    penalty = kl_fraction * float(valid.std()) if kl_fraction else 0.0
    tables = np.empty((length - 2, alphabet, alphabet))
    future = c.astype(np.float64, copy=True)
    for t in range(length - 1, 1, -1):
        i, j = np.triu_indices(t + 1, 1)
        codes = (x[:, i] * alphabet + x[:, j]).ravel()
        targets = (c if continuation == "fixed" else future)[:, i, j]
        counts = np.bincount(codes, minlength=alphabet**2)
        sums = np.bincount(codes, weights=targets.ravel(), minlength=alphabet**2)
        means = np.full(alphabet**2, targets.mean(), dtype=np.float64)
        np.divide(sums, counts, out=means, where=counts > 0)
        table = tables[t - 2]
        table[:] = means.reshape(alphabet, alphabet)
        if t == 2 or continuation == "fixed":
            continue
        i, j = np.triu_indices(t, 1)
        pairs = ((j, t), (i, t), (i, j))
        scores = np.stack([table[x[:, a], x[:, b].reshape(len(x), -1)] for a, b in pairs], -1)
        returns = np.stack([future[:, a, b] for a, b in pairs], -1)
        future[:, i, j] = _backup(scores, returns, penalty)
    return ValuePolicy(tables)
