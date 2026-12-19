"""Small, NumPy-only checks shared by the episode-level evidence replays."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def load(root: Path):
    manifest = json.loads((root / "reference.json").read_text())
    path = root / "episodes.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError(f"Paired evidence digest mismatch in {root.name}")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}, manifest["expected"]


def validate(actual, expected, path="result"):
    """Check the complete reported set, including both ends of each interval."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Unexpected result keys at {path}")
        for key, value in expected.items():
            validate(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Wrong number of values at {path}")
        for index, value in enumerate(expected):
            validate(actual[index], value, f"{path}[{index}]")
    elif not math.isfinite(actual) or not math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-11):
        raise ValueError(f"Recomputed {path} = {actual}, expected {expected}")


def paired(deltas, families, *, seed, draws):
    """Bootstrap whole families. Each input is one matched difference per episode."""
    _, index, counts = np.unique(families, return_inverse=True, return_counts=True)
    n = len(counts)
    if n < 2 or not np.all(counts == counts[0]):
        raise ValueError("Expected balanced families")
    raw = np.stack(list(deltas.values()), axis=-1)
    if raw.shape != (len(families), len(deltas)) or not np.isfinite(raw).all():
        raise ValueError("Expected finite paired episode differences")
    means = np.zeros((n, len(deltas)))
    np.add.at(means, index, raw)
    means /= counts[:, None]
    rng = np.random.default_rng(seed)
    boot = np.empty((draws, len(deltas)))
    for start in range(0, draws, 512):
        size = min(512, draws - start)
        samples = rng.integers(n, size=(size, n))
        weights = np.bincount((samples + n*np.arange(size)[:, None]).ravel(),
                              minlength=size*n).reshape(size, n)
        boot[start:start + size] = weights @ means / n
    lower, upper = np.quantile(boot, [.025, .975], axis=0)
    return {k: [float(means[:, j].mean()), float(lower[j]), float(upper[j])]
            for j, k in enumerate(deltas)}
