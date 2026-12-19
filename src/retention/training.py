"""Run matched selector fits on any adapter supplying features and pair costs."""
from functools import lru_cache
from typing import Protocol

import numpy as np

from .methods import value


class SymbolData(Protocol):
    symbols: np.ndarray
    alphabet_size: int

    def costs(self, objective: str) -> np.ndarray: ...


class FeatureData(Protocol):
    features: np.ndarray

    def costs(self, objective: str) -> np.ndarray: ...


def fit_values(data: SymbolData, config):
    """Yield (name, fitted policy) without accessing held-out outcomes."""
    symbols = data.symbols
    for objective in config["objectives"]:
        costs = data.costs(objective)
        for name, kwargs in config["continuations"].items():
            policy = value.fit(symbols, costs, alphabet=data.alphabet_size, **kwargs)
            yield f"{name}_{objective}", policy


def fit_networks(data: FeatureData, config, seed):
    """Share initialization within a seed, with a fresh optimizer for every arm."""
    from .methods import neural
    import torch

    features = torch.as_tensor(data.features, dtype=torch.float32)
    costs = lru_cache(maxsize=None)(data.costs)

    def train(*, mode, objective, epochs, initial=None, paths=None):
        table = torch.as_tensor(costs(objective), dtype=torch.float32)
        return neural.fit(
            features, table, seed=seed, initial=initial, epochs=epochs, mode=mode, paths=paths,
            imitation_cost=table if mode == "imitation" else None, **config["optimizer"]
        )

    starts = config["starts"]
    if not starts or not set(starts) <= {"warm", "cold"}:
        raise ValueError("Unknown initialization")
    initial = None
    if "warm" in starts:
        initial = train(**config["initialization"])
        yield "base", initial
    for start in starts:
        for name, args in config["arms"].items():
            run = train(initial=initial if start == "warm" else None, epochs=config["epochs"], **args)
            yield f"{start}_{name}", run
