"""Compress to Remember adaptation with optional recurrent bounded slots."""

from __future__ import annotations

import math

import torch
from torch import nn


class Compressor(nn.Module):
    def __init__(self, d, width=128, layers=2, heads=4, slots=2, *, action_dim=2, age_scale=8.0):
        super().__init__()
        if (
            min(d, slots, width, heads, layers, action_dim, age_scale) <= 0
            or width % heads
            or not math.isfinite(age_scale)
        ):
            raise ValueError(
                "Positive dimensions and age scale required. Width must divide into heads."
            )
        self.d, self.slots, self.width = d, slots, width
        self.action_dim, self.age_scale = action_dim, age_scale
        self.embed = nn.Linear(d + action_dim + 1, width)
        self.slot_in = nn.Linear(width, width)  # recurrent variant: previous slots as tokens
        self.step_in = nn.Linear(action_dim, width)  # recurrent variant: last executed action
        self.queries = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.kind = nn.Embedding(3, width)  # history frame / previous slot / step token
        block = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.to_item = nn.Linear(width, d + action_dim + 1)

    def _run(self, tokens, valid):
        rows, n = tokens.shape[:2]
        if valid.shape != (rows, n) or valid.dtype != torch.bool or not valid.any(1).all():
            raise ValueError("Each row needs at least one valid token")
        if not torch.isfinite(tokens[valid]).all():
            raise ValueError("Nonfinite input tokens")
        tokens = tokens.masked_fill(~valid[..., None], 0.0)
        x = torch.cat([tokens, self.queries[None].expand(rows, -1, -1)], 1)
        valid = torch.cat([valid, torch.ones(rows, self.slots, dtype=torch.bool, device=x.device)], 1)
        blocked = torch.zeros(n + self.slots, n + self.slots, dtype=torch.bool, device=x.device)
        blocked[:n, n:] = True  # history tokens never read the queries
        out = self.blocks(x, mask=blocked, src_key_padding_mask=~valid)
        return self.norm(out[:, n:])

    def items(self, memory):
        out = self.to_item(memory)
        return (
            out[..., : self.d],
            out[..., self.d : -1],
            self.age_scale * nn.functional.softplus(out[..., -1]),
        )

    def compress(self, p, past, age, valid):
        """One pass over features [N,T,D], action summaries [N,T,A], ages and valid masks [N,T]."""
        features = torch.cat([p, past, age[..., None] / self.age_scale], -1)
        tokens = self.embed(features.masked_fill(~valid[..., None], 0)) + self.kind.weight[0]
        return self._run(tokens, valid)

    def fold(self, memory, p_new, last_action):
        """Recurrent form: previous slots + one arriving frame + the last executed action -> new slots."""
        rows = p_new.shape[0]
        if memory is not None and memory.shape != (rows, self.slots, self.width):
            raise ValueError("Previous memory must contain exactly the configured slots")
        zeros = p_new.new_zeros(rows, self.action_dim + 1)
        frame = self.embed(torch.cat([p_new, zeros], -1))[:, None] + self.kind.weight[0]
        step = self.step_in(last_action)[:, None] + self.kind.weight[2]
        tokens = [frame, step]
        if memory is not None:
            tokens.insert(0, self.slot_in(memory) + self.kind.weight[1])
        tokens = torch.cat(tokens, 1)
        return self._run(tokens, torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device))


def schedule(step, steps, warmup=100):
    if step < warmup:
        return (step + 1) / warmup
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
