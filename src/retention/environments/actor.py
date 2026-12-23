"""Stream adapters for the sampled actor-critic. The planner stays frozen."""
import torch


class ArrayStream:
    def __init__(self, features, budget, loss=None):
        self.x = torch.as_tensor(features, dtype=torch.float32)
        if self.x.ndim != 3 or not self.x.numel() or not 0 < budget < self.x.size(1):
            raise ValueError("Expected [episodes, items, features] with more items than slots")
        self.budget = budget
        self.steps = torch.full((len(self.x),), self.x.size(1) - budget, dtype=torch.long)
        self.rows = torch.arange(len(self.x))
        self.cost = loss

    def features(self, rows, clock, pool):
        return self.x[rows[:, None], pool]

    def weights(self, n):
        weights = torch.zeros(n)
        weights[-1] = 1
        return weights


def physical(data):
    """Decode only the requested memories and score the resulting load."""
    x = torch.as_tensor(data.tokens, dtype=torch.long)
    y = torch.as_tensor(data.outcomes, dtype=torch.float32)
    world = torch.as_tensor(data.world, dtype=torch.float64)

    def loss(rows, clock, kept):
        records = x[rows[:, None], kept]
        grid = records.new_full((len(rows), 16), 16)
        grid.scatter_(1, records >> 4, records % 16)
        scores = world[grid[:, :8, None], grid[:, None, 8:]]
        action = scores.flatten(1).argmax(1)
        return 1 - y[rows, action]

    return ArrayStream(data.features, 2, loss)


def pair_stream(data, budget):
    """Terminal MSE for the existing pair NPZ format, gathered at sampled indices."""
    if budget != 2:
        raise ValueError("The pair NPZ format defines losses for exactly two slots")
    if hasattr(data, "observed"):
        import numpy as np

        def loss(rows, clock, kept):
            i, j = kept.T.numpy()
            r = rows.numpy()
            if callable(data._forecasts):
                raise ValueError("Use the Streams API for live world-model callbacks")
            diff = data._forecasts[r, i, j].astype(np.float64) - data.observed[r]
            return torch.from_numpy(np.square(diff).mean(axis=(1, 2)))
    else:
        costs = torch.as_tensor(data.costs("mse"))
        if costs.shape != (*data.features.shape[:2], data.features.shape[1]):
            raise ValueError("cost_mse must have shape [episodes, items, items]")

        def loss(rows, clock, kept):
            return costs[rows, kept[:, 0], kept[:, 1]].double()

    return ArrayStream(data.features, budget, loss)


def train(data, config, seed):
    from ..methods.actor_critic import Settings, fit

    if data.budget != config["budget"]:
        raise ValueError("Data and configuration have different slot budgets")
    settings = Settings(**{k: v for k, v in config.items() if k not in ("budget", "seeds", "actor_seeds")})
    return fit(data, data.rows, seed=config["actor_seeds"][str(seed)], settings=settings)
