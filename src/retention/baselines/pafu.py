"""PaFu-KV adaptation. Distill block-balanced attention into a causal salience score."""

import numpy as np
import torch
from torch import nn

from .stream import write_once


@torch.no_grad()
def teacher_salience(attention, *, query_times=None, key_times=None):
    """Offline labels from a single attention matrix [queries, keys]."""
    a = torch.as_tensor(attention)
    if a.ndim != 2 or not a.numel() or not a.is_floating_point() or not torch.isfinite(a).all():
        raise ValueError("Expected a finite floating attention matrix")

    def times(values, n):
        t = (
            torch.arange(n, device=a.device)
            if values is None
            else torch.as_tensor(values, device=a.device)
        )
        if t.shape != (n,) or not torch.isfinite(t).all():
            raise ValueError("Each attention row and column needs a timestamp")
        return t

    q = times(query_times, a.shape[0])[:, None]
    k = times(key_times, a.shape[1])[None, :]
    peaks = torch.stack([a.masked_fill(~mask, -torch.inf).amax(0) for mask in (q < k, q == k, q > k)])
    present = torch.isfinite(peaks)
    return peaks.masked_fill(~present, 0).sum(0) / present.sum(0)


def write_features(value, recent):
    """Concatenate the arriving feature, difference to current, and recent mean."""
    if value is None or recent.ndim != 2 or not len(recent) or value.shape != recent.shape[1:]:
        raise ValueError("Expected a feature vector and a nonempty recent window of the same width")
    return torch.cat((value, value - recent[-1], recent.mean(0)))


class SalienceHead(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit(features, labels, *, seed, hidden=128, steps=1000, batch=256, lr=1e-3):
    """Train on precomputed causal write features and offline teacher labels."""
    x = torch.as_tensor(features, dtype=torch.float32).detach()
    y = torch.as_tensor(labels, dtype=x.dtype, device=x.device).detach()
    if x.ndim != 2 or not x.numel() or y.shape != (len(x),) or min(batch, steps, hidden, lr) <= 0:
        raise ValueError("Expected feature rows, aligned labels and positive training parameters")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Nonfinite features or salience labels")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = SalienceHead(x.shape[1], hidden).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        ix = torch.as_tensor(rng.integers(0, len(x), size=batch), device=x.device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.smooth_l1_loss(model(x[ix]), y[ix])
        loss.backward()
        optimizer.step()
    return model.eval()


def online(model, budget):
    def score(value, *, recent):
        return model(write_features(value, recent)[None])[0]

    return write_once(budget, score)
