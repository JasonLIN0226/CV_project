"""Load policies saved by the training CLI without deserializing arbitrary Python code."""
from pathlib import Path

import numpy as np

from .methods.value import ValuePolicy


def load(path: Path):
    with np.load(path, allow_pickle=False) as params:
        if "values" in params:
            return ValuePolicy(params["values"])
        import torch
        from .methods.neural import Policy

        width, inputs = params["net.0.weight"].shape
        policy = Policy((inputs - 1) // 3, width)
        policy.load_state_dict({key: torch.from_numpy(params[key]) for key in params.files})
        return policy.eval()
