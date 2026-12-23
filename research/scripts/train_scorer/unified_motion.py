"""Motion v2, fit512 / check2. Score only the sampled terminal memories."""

import os
from pathlib import Path

import numpy as np
import torch

from bounded_memory import runs
from bounded_memory.environments.motion_v2 import fresh, frozen
from bounded_memory.methods.deletion_cost.motion_v2_exact import pool_statistics


def _records(root, scenes):
    records = [r for r in fresh.records(root) if r["scene_index"] in scenes]
    records.sort(key=lambda r: r["scene_index"])
    if [r["scene_index"] for r in records] != [i for i in scenes for _ in range(2)]:
        raise ValueError("Motion requires two siblings per scene")
    for a, b in zip(records[::2], records[1::2], strict=True):
        if a["sibling"] != b["id"] or b["sibling"] != a["id"]:
            raise ValueError("Motion sibling identity mismatch")
    return records


class Motion:
    budget = 2

    def __init__(self, assets, root, train, check, device):
        self.device = device
        self.models = assets.models
        if len(self.models) != 3:
            raise ValueError("Motion requires all three frozen world models")
        self.decoder = tuple(torch.as_tensor(getattr(assets.decoder, name), dtype=torch.float64, device=device)
                             for name in ("mean", "std", "weight", "bias"))
        records = train + check
        self.train_ids = torch.arange(len(train), device=device)
        self.eval_ids = torch.arange(len(train), len(records), device=device)
        self.groups = torch.tensor([r["scene_index"] for r in records], device=device)
        self.steps = torch.tensor([r["query"] - 5 for r in records], device=device)
        # A frame becomes eligible after four newer frames. The first pool is
        # (0,1,2) at video time 6. Keep only observations through the query.
        n, t = len(records), max(r["query"] for r in records) + 1
        z = np.zeros((n, t, 5120), np.float32)
        p = np.zeros((n, t, assets.basis["projection"].shape[1]), np.float32)
        prefix = np.zeros((n, t, 2), np.float32)
        actions = np.empty((n, 6, 2), np.float32)
        targets = np.empty((n, 2, 2), np.float64)
        cues = np.full((n, 2), -1, np.int64)
        project = assets.reader.load_reference("model").project
        norm = assets.store.norm
        for i, rec in enumerate(records):
            q = rec["query"]
            with np.load(root / "features" / "episodes" / f"{rec['id']}.npz", allow_pickle=False) as f:
                raw = f["features"][:q + 1]
            z[i, :q + 1] = (raw - norm["mean"]) / norm["std"]
            p[i, :q + 1] = project(z[i, :q + 1], assets.basis)
            with np.load(root / "dataset" / rec["obs"], allow_pickle=False) as f:
                if int(f["query"]) != q or q < 6:
                    raise ValueError(f"Invalid query for {rec['id']}")
                a = f["actions"]
            prefix[i, 1:q + 1] = np.cumsum(a[:q], axis=0)
            actions[i] = a[q:q + 6]
            with np.load(root / "dataset" / rec["eval"], allow_pickle=False) as f:
                targets[i] = f["states"][[q + 3, q + 6]]
                if i >= len(train):
                    # Evaluation-only first and last visible post-kick frames.
                    cues[i] = f["evidence"]
        if not all(np.isfinite(x).all() for x in (z, p, prefix, actions, targets)):
            raise ValueError("Nonfinite Motion data")
        self.z, self.p, self.prefix, self.actions, self.targets, self.cues = (
            torch.as_tensor(x, device=device) for x in (z, p, prefix, actions, targets, cues))
        self.recent = torch.arange(-3, 1, device=device)
        self.types = torch.tensor([0, 0, 0, 0, 1, 1], device=device)
        self.slot = torch.eye(3, device=device)
        self.scale = torch.tensor([1, 1, 1, 4, 4, 4, 16, 16, 4, 4], device=device)

    def weights(self, steps: int):
        w = torch.zeros(steps, device=self.device)
        w[-1] = 1
        return w

    @torch.no_grad()
    def features(self, rows, clock, pool):
        # Exactly the causal salience calculation in FrozenAssets.salience,
        # restricted to the visited pool instead of a full clock-by-frame grid.
        times, order = pool.sort(dim=1)
        candidates = self.p[rows[:, None], times]
        delta = candidates - self.p[rows, clock + 6][:, None]
        x = torch.cat((candidates, delta), dim=-1)
        bonus = torch.log1p(delta.square().mean(-1))
        scores = torch.stack([m.score(x).squeeze(-1) + bonus for m in self.models])
        salience = scores.double().softmax(-1).mean(0).float()
        stats = pool_statistics(salience, *times.diff(dim=1).unbind(1)) / self.scale
        rank = order.argsort(dim=1)
        return torch.cat((stats[:, None].expand(-1, 3, -1), self.slot[rank],
                          salience.gather(1, rank).unsqueeze(-1)), dim=-1)

    @torch.no_grad()
    def cost(self, rows, clock, kept):
        # Vectorized FrozenAssets.sample at the final query. The six known
        # actions enter the world model only, never the selector.
        q = self.steps[rows] + 5
        torch._assert_async((q == clock + 6).all(), "Motion is terminal-only")
        times = torch.cat((q[:, None] + self.recent, kept.sort(dim=1).values), dim=1)
        batch = dict(z=self.z[rows[:, None], times], current=self.z[rows, q],
                     projected_z=self.p[rows[:, None], times], projected_current=self.p[rows, q],
                     mask=torch.ones_like(times, dtype=torch.bool), type=self.types.expand_as(times),
                     age=(q[:, None] - times).float(), actions=self.actions[rows],
                     past_actions=self.prefix[rows, q][:, None] - self.prefix[rows[:, None], times])
        mean, std, weight, bias = self.decoder
        target = self.targets[rows]
        loss = 0.
        for model in self.models:
            predicted = model(batch).double()
            decoded = ((predicted - mean) / std) @ weight + bias
            loss = loss + (decoded - target).square().mean((1, 2))
        return (loss / len(self.models)).float()

    def metrics(self, rows, clock, kept):
        return {"cue_pair": (kept.sort(dim=1).values == self.cues[rows]).all(1).float()}


def load(variant: str, seed: int, device: torch.device):
    if variant not in ("stats", "motion", "") or seed not in (17, 29, 43):
        raise ValueError("Motion stats uses selector seeds 17, 29 and 43")
    scratch = Path(os.environ["BM_SCRATCH"])
    os.environ.setdefault("BM_REPO", str(runs.REPO))
    base = Path(os.environ.get("BM_MOTION_ROOT", scratch / "motion_v2_frozen"))
    if not (base / "motion-v2-20261031-deployment3").is_dir():
        base = scratch / "motion_v2_baselines_20261204" / "frozen"
    os.environ["BM_MOTION_ROOT"] = str(base)
    cfg = runs.load_config(runs.REPO / "configs/motion_v2/stats_risk.yaml")
    root = Path(cfg["fresh"]["root"])
    train = _records(root, range(512))
    check = _records(root, range(1312, 1824))
    assets = frozen.load(frozen.Paths.from_config(cfg["assets"]), device)
    return Motion(assets, root, train, check, device)
