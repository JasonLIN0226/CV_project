"""Generic precomputed world-model losses. No task name or simulator is required."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PairData:
    arrays: dict[str, np.ndarray]

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            if "forecasts" in data.files:
                from .forecasts import Forecasts
                return Forecasts(**dict(data))
            return cls(dict(data))

    @property
    def features(self):
        return self.arrays["features"]

    @property
    def symbols(self):
        return self.arrays["symbols"]

    @property
    def alphabet_size(self):
        return int(self.arrays["alphabet_size"].item())

    def costs(self, objective):
        return self.arrays["cost_" + objective]

    def measure(self, ids):
        rows = np.arange(len(ids))
        return {k[5:]: v[rows, ids[:, 0], ids[:, 1]]
                for k, v in self.arrays.items() if k.startswith("cost_")}
