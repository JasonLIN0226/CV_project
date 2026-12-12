"""Compress to Remember and FrameMorrow using the frozen hidden-CoG PushT predictor.

Full-history PACC distils the reader's own output on every eligible slot. Its
teacher extrapolates past the two-slot training distribution; pacc_teacher_full
reports that same teacher directly. Recurrent PACC folds once per arriving frame.
FrameMorrow uses the existing selector and losses, with a twelve-frame continuation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ...methods.framemorrow import pusht as fm
from ...methods.pacc.compressor import Compressor, _schedule
from . import train_pusht_cog_predictor as predictor


COMPRESSION_METHODS = (
    "pacc_full", "pacc_recurrent", "pacc_teacher_full",
    "fm_ijepa_published", "fm_ijepa_online", "fm_ijepa_teacher_top2",
)
DINO_METHODS = ("fm_dinov2_published", "fm_dinov2_online", "fm_dinov2_teacher_top2")
HORIZON = max(predictor.HORIZONS)


@dataclass
class _Inputs:
    present: torch.Tensor
    future_actions: torch.Tensor
    projected: torch.Tensor
    history_actions: torch.Tensor
    ages: torch.Tensor
    valid: torch.Tensor
    fold_actions: torch.Tensor

    def read(self, model, projected, actions, ages, valid):
        slots = torch.cat([projected, ages[..., None] / 64.0, actions], dim=-1)
        return model(self.present, slots, valid.float(), self.future_actions)

    def full_teacher(self, model):
        return self.read(model, self.projected, self.history_actions, self.ages, self.valid)

    def compress(self, model, compressor, variant):
        if variant == "full":
            memory = compressor.compress(self.projected, self.history_actions, self.ages, self.valid)
        elif variant == "recurrent":
            memory = None
            for t in range(self.projected.shape[1]):
                updated = compressor.fold(memory, self.projected[:, t], self.fold_actions[:, t])
                memory = updated if memory is None else torch.where(self.valid[:, t, None, None], updated, memory)
        else:
            raise ValueError(variant)
        projected, actions, ages = compressor.items(memory)
        return self.read(model, projected, actions, ages, torch.ones_like(ages))


class _ProjectedEpisodes:
    """Pack past projected observations and planned actions once, using the predictor's item schema."""

    def __init__(self, episodes, batcher, device):
        self.device = device
        self.queries = np.array([e["query_frame"] for e in episodes])
        self.projected = pad_sequence([
            torch.as_tensor(batcher.p[e["id"]][:q + 1]) for e, q in zip(episodes, self.queries)
        ], batch_first=True).to(device)
        self.actions = pad_sequence([
            torch.as_tensor(e["actions"][:q + HORIZON]) for e, q in zip(episodes, self.queries)
        ], batch_first=True).to(device)

    def inputs(self, indices, clocks):
        rows = torch.as_tensor(indices, device=self.device)[:, None]
        query = torch.as_tensor(clocks, device=self.device)[:, None]
        history = torch.arange(int(max(clocks)) - predictor.R + 1, device=self.device)
        recent = query + torch.arange(1 - predictor.R, 1, device=self.device)
        future = query + torch.arange(HORIZON, device=self.device)
        ages = query - history
        return _Inputs(
            torch.cat([self.projected[rows, recent], self.actions[rows, recent - 1]], dim=-1),
            self.actions[rows, future],
            self.projected[rows, history],
            self.actions[rows, (history - 1).clamp_min(0)],
            ages.float(), ages >= predictor.R,
            self.actions[rows, history + predictor.R - 1],
        )


def _train_compressor(model, data, variant, seed, device, output_dim, *, steps=3000, batch=64,
                      width=128, layers=2, checkpoint=None, tag=None):
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        compressor = Compressor(predictor.RANK, width=width, layers=layers)
    compressor.to(device).train()
    optimizer = torch.optim.AdamW(compressor.parameters(), lr=3e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: _schedule(s, steps))
    configuration = dict(variant=variant, seed=seed, steps=steps, batch=batch, width=width,
                         layers=layers, device=torch.device(device).type, tag=tag)
    start = 0
    losses = []
    if checkpoint is not None and checkpoint.is_file():
        saved = torch.load(checkpoint, weights_only=True, map_location=device)
        if saved["configuration"] != configuration:
            raise ValueError(f"incompatible compressor checkpoint: {checkpoint}")
        compressor.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        rng.bit_generator.state = json.loads(saved["rng"])
        start, losses = saved["step"], saved["losses"]

    for step in range(start, steps):
        idx = rng.integers(len(data.queries), size=batch)
        clocks = [q if rng.random() < 0.5 else int(rng.integers(predictor.R + predictor.B, q + 1))
                  for q in data.queries[idx]]
        inputs = data.inputs(idx, clocks)
        with torch.no_grad():
            teacher = inputs.full_teacher(model)
        student = inputs.compress(model, compressor, variant)
        # In the reader's orthonormal output basis this equals MSE over the decoded I-JEPA features.
        loss = (student - teacher).square().sum(dim=-1).mean() / output_dim
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(compressor.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            losses.append(float(loss.detach()))
            print(f"PACC {variant} seed {seed}, step {step + 1}/{steps}, loss {losses[-1]:.6f}", flush=True)
            if checkpoint is not None:
                temporary = checkpoint.with_suffix(f".{os.getpid()}.tmp")
                torch.save(dict(configuration=configuration, model=compressor.state_dict(),
                                optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                                rng=json.dumps(rng.bit_generator.state), step=step + 1, losses=losses), temporary)
                temporary.replace(checkpoint)
    return compressor.eval(), {**configuration, "distillation_mse": losses}


def _training_tag(episodes, bases, model):
    digest = hashlib.sha256()
    for e in episodes:
        digest.update(e["id"].encode())
        digest.update(e.get("observations_sha256", "").encode())
    for key in ("mean", "std", "proj_mean", "proj"):
        digest.update(np.ascontiguousarray(bases[key]).view(np.uint8))
    for value in model.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().view(np.uint8))
    return digest.hexdigest()


@torch.inference_mode()
def _score_compression(model, compressor, variant, val_eps, batcher, bases, device):
    data = _ProjectedEpisodes(val_eps, batcher, device)
    out = []
    for start in range(0, len(val_eps), 64):
        idx = np.arange(start, min(start + 64, len(val_eps)))
        inputs = data.inputs(idx, data.queries[idx])
        coeff = inputs.full_teacher(model) if compressor is None else inputs.compress(model, compressor, variant)
        current = torch.from_numpy(np.stack([batcher.std[val_eps[i]["id"]][data.queries[i]] for i in idx]))
        out.append(predictor.decode(coeff.cpu(), current, bases).numpy())
    return np.concatenate(out)


def _fm_episodes(episodes):
    return [SimpleNamespace(id=e["id"], pair=e["family_id"], q=e["query_frame"], actions=e["actions"])
            for e in episodes]


def _frame_choices(method, train_eps, val_eps, batcher, seed, device, checkpoint, tag):
    published = method.endswith("_published")
    privileged = method.endswith("_teacher_top2")

    def visual(episodes, past_only=False):
        features = {}
        for e in episodes:
            array = e["fm_visual"] if method.startswith("fm_dinov2_") else batcher.std[e["id"]]
            features[e["id"]] = array[:e["query_frame"] + 1] if past_only else array
        return features

    val = _fm_episodes(val_eps)
    if privileged:
        return fm.select_teacher(val, visual(val_eps), device, horizon=HORIZON), {}
    variant = "published" if published else "online"
    selector, info = fm.train(_fm_episodes(train_eps), visual(train_eps), seed, device,
                              variant=variant, horizon=HORIZON, checkpoint=checkpoint, tag=tag)
    select = fm.select_published if published else fm.select_online
    return select(selector, val, visual(val_eps, past_only=True), device, horizon=HORIZON), info


def run_compression_baseline(method, train_eps, val_eps, model, batcher, bases, seed, device="cpu",
                             *, checkpoint=None, metadata=None):
    """Return standardized +6/+12 predictions in val_eps order and any discrete kept frames.

    Inputs match the original reader's Batcher. Optional DINOv2 features use the
    fm_visual field and change the selector and its teacher only. Compressor
    outputs are two synthetic items and have no discrete marker-hit metric.
    """
    if method not in COMPRESSION_METHODS + DINO_METHODS:
        raise ValueError(method)
    if not all(e["split"] == "train" for e in train_eps):
        raise ValueError("baseline fitting requires the training split")
    if not all(e["split"] == "validation" for e in val_eps):
        raise ValueError("PushT baseline evaluation requires the validation split")
    reader = copy.deepcopy(model).to(device).eval().requires_grad_(False)
    tag = None
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tag = method + ":" + _training_tag(train_eps, bases, model)
    info = {}
    if method.startswith("pacc_"):
        variant = method.removeprefix("pacc_")
        compressor = None
        if variant != "teacher_full":
            data = _ProjectedEpisodes(train_eps, batcher, device)
            compressor, info = _train_compressor(reader, data, variant, seed, device, len(bases["mean"]),
                                                  checkpoint=checkpoint, tag=tag)
        predictions = _score_compression(reader, compressor, variant, val_eps, batcher, bases, device)
        kept = None
    else:
        kept, info = _frame_choices(method, train_eps, val_eps, batcher, seed, device, checkpoint, tag)
        predictions, _ = predictor.predict(reader.cpu(), batcher, list(zip(val_eps, kept)), bases)
    if metadata is not None:
        metadata.update(info)
    return predictions, kept
