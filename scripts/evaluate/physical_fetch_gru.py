"""Two-byte recurrent control for Fetch calibration, with a late decision goal."""
from __future__ import annotations

from numbers import Integral
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Controller(nn.Module):
    """A state is two offset-binary bytes. There is no auxiliary clock or cache."""

    def __init__(self, goals):
        super().__init__()
        self.goals = goals
        self.encoder = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 32), nn.Tanh())
        self.cell = nn.GRUCell(32, 2)
        self.head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                  nn.Linear(64, 16*goals))
        with torch.no_grad():
            nn.init.xavier_uniform_(self.cell.weight_ih)
            for gate in self.cell.weight_hh.chunk(3):
                nn.init.orthogonal_(gate)
            self.cell.bias_hh.zero_()
            self.cell.bias_ih.zero_()
            self.cell.bias_ih[2:4] = 1.

    @staticmethod
    def initial(batch):
        return torch.full((batch, 2), 128, dtype=torch.uint8)

    @staticmethod
    def pack(h):
        return (h.clamp(-1, 1).mul(127).round()+128).to(torch.uint8)

    @staticmethod
    def unpack(state):
        return (state.float()-128)/127

    def encode(self, token):
        ids = torch.stack((token >> 4, token & 15), dim=-1).long()
        x = torch.cat((F.one_hot(ids, 16).float().flatten(-2), ids.float()/7.5-1), dim=-1)
        return self.encoder(x)

    def logits(self, h):
        return self.head(4*h).reshape(-1, 16, self.goals)

    def forward(self, x):
        h = self.unpack(self.initial(len(x)))
        for feature in self.encode(x).unbind(1):
            raw = self.cell(feature, h)
            h = self.unpack(self.pack(raw)) + (raw-raw.detach())
        return self.logits(h)

    @torch.no_grad()
    def step(self, state, token):
        if (state.dtype != torch.uint8 or token.dtype != torch.uint8
                or token.ndim != 1 or state.shape != (len(token), 2)):
            raise ValueError("Expected two state bytes and one observation byte per episode")
        return self.pack(self.cell(self.encode(token), self.unpack(state)))

    @torch.no_grad()
    def predict(self, x):
        state = self.initial(len(x))
        for token in x.unbind(1):
            state = self.step(state, token)
        return state, self.logits(self.unpack(state)).sigmoid()


def _tokens(x):
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.ndim != 2 or min(x.shape) < 1:
        raise ValueError("Require non-empty uint8 histories of shape (episodes, trials)")
    return torch.from_numpy(x.copy(order="C"))


def fit(train_x, train_y, dev_x, seed=17, epochs=60):
    """Train on success tables only. The final checkpoint scores all 16 launches per goal."""
    x, dev = _tokens(train_x), _tokens(dev_x)
    y = np.asarray(train_y)
    if (y.ndim != 3 or y.shape[:2] != (len(x), 16) or y.shape[2] < 1 or y.dtype.kind not in "buif"
            or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1):
        raise ValueError("Expected finite success probabilities of shape (episodes, 16, goals)")
    if (not isinstance(seed, Integral) or not 0 <= seed < 2**63
            or not isinstance(epochs, Integral) or epochs < 1):
        raise ValueError("Require a nonnegative seed and positive epoch count")
    y = torch.from_numpy(y.astype(np.float32, order="C", copy=True))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            model = Controller(y.shape[2])
            with torch.no_grad():
                prior = (y.sum(0)+.5)/(len(y)+1)
                model.head[-1].bias.copy_(torch.logit(prior).flatten())
            rng = torch.Generator(device="cpu").manual_seed(int(seed)+1)
            batch_size = min(64, len(x))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=1e-4)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, int(epochs), eta_min=.0006)
            updates = 0
            start = perf_counter()
            for _ in range(epochs):
                for idx in torch.randperm(len(x), generator=rng).split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    updates += 1
                decay.step()
            fit_seconds = perf_counter()-start
            model.eval()
            start = perf_counter()
            state, scores = model.predict(dev)
            decisions = scores.argmax(1)
            inference_seconds = perf_counter()-start
            if not torch.isfinite(scores).all() or state.numel() != 2*len(dev):
                raise RuntimeError("Invalid recurrent controller output")
            return dict(decisions=decisions.numpy(), scores=scores.numpy(), state=state.numpy(),
                        parameter_count=sum(p.numel() for p in model.parameters()),
                        bytes=2, seed=int(seed), epochs=int(epochs), updates=updates,
                        batch_size=batch_size, train_seconds=fit_seconds, inference_seconds=inference_seconds,
                        seconds=fit_seconds+inference_seconds, threads=1,
                        writes=int(dev.numel()), action_tables=len(dev), torch=str(torch.__version__))
    finally:
        torch.set_num_threads(threads)
