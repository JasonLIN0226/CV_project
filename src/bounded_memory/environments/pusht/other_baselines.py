"""PaFu-KV adaptations and causal selection controls for hidden-CoG PushT.

The released PushT predictor has mean/max slot pooling. For attention supervision
we fit the repository's Gate DynamicsPredictor to PushT training episodes only.
It reads the full eligible history and the action plan and predicts the +6/+12
standardized latent changes in the released 128-dimensional output basis. Its
softmax pooling weights provide the original Gate PaFu implementations' labels.
Only the separate auxiliary reader and salience students are fitted. Every
reported forecast comes from the same released, frozen PushT model.

pafu_kv_aux scores each frame once when it leaves the present. pafu_kv_repo_aux
re-scores the three resident candidates on eviction. aux_attention uses the
auxiliary reader's current-frame attention on the same candidates. Only the
pafu_teacher_top2 diagnostic can read validation observations through query+6.
Prediction surprise issues a recent-only +6 forecast with the last executed
action held. The policy scores a frame only when that forecast matures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ...environments.gate.protocol import pooling_attention
from ...evaluation.heuristics.gate import update
from ...evaluation.heuristics.weaver import weaver_sparse
from ...methods.pafu_kv import gate as pafu
from ...methods.pafu_kv import repo_adaptation as pafu_repo
from ...predictors.dynamics import DynamicsPredictor
from . import train_pusht_cog_predictor as P


ATTENTION_METHODS = ("pafu_kv_aux", "pafu_kv_repo_aux", "aux_attention", "pafu_teacher_top2")
OTHER_METHODS = (*ATTENTION_METHODS, "prediction_surprise", "keep_first", "weaver_sparse")


@dataclass
class _PaFuEpisode:
    id: str
    pair: str
    q: int
    p: np.ndarray
    actions: np.ndarray

    @property
    def candidates(self):
        return self.q - P.R + 1


def _views(episodes, batcher, *, future=0):
    views = []
    for e in episodes:
        q = e["query_frame"]
        p = batcher.p[e["id"]][:q + future + 1]
        if len(p) != q + future + 1:
            raise ValueError("Episode lacks the requested observation prefix")
        views.append(_PaFuEpisode(e["id"], e["family_id"], q, p, e["actions"][:q]))
    return views


def _teacher_data(episodes, batcher, bases, device):
    if not episodes or any(e["split"] != "train" for e in episodes):
        raise ValueError("The auxiliary attention reader requires training episodes only")
    n = len(episodes)
    max_keys = max(e["query_frame"] - P.R + 1 for e in episodes)
    keys = np.zeros((n, max_keys, P.RANK), np.float32)
    mask = np.zeros((n, max_keys), bool)
    ages = np.zeros((n, max_keys), np.float32)
    past_actions = np.zeros((n, max_keys, 2), np.float32)
    currents, plans, targets = [], [], []
    for i, e in enumerate(episodes):
        q, a = e["query_frame"], e["actions"]
        p, z = batcher.p[e["id"]], batcher.std[e["id"]]
        times = np.arange(q - P.R + 1)
        keys[i, times] = p[times]
        mask[i, times] = True
        ages[i, times] = q - times
        # PushT actions are absolute pusher targets. This is the displacement
        # between the last target at the query and the one at the stored frame.
        past_actions[i, times] = a[q - 1] - a[np.maximum(times - 1, 0)]
        currents.append(p[q])
        plans.append(a[q:q + max(P.HORIZONS)])
        targets.append(z[q + np.array(P.HORIZONS)] - z[q] - bases["target_mean"])
    arr = {
        "projected_z": keys, "projected_current": np.stack(currents),
        "age": ages, "past_actions": past_actions, "actions": np.stack(plans),
        "mask": mask, "type": mask.astype(np.int64),
        "z": np.zeros((n, max_keys, 1), np.float32),
        "current": np.zeros((n, P.RANK), np.float32),
    }
    tensors = {k: torch.from_numpy(v).to(device) for k, v in arr.items()}
    # The basis is orthonormal. MSE in these coordinates has the same minimizer
    # as the released full latent MSE for predictions in this output subspace.
    residuals = torch.from_numpy(np.stack(targets)).to(device)
    coefficients = residuals @ torch.from_numpy(bases["out_basis"]).to(device)
    return tensors, coefficients


def _train_attention_teacher(episodes, batcher, bases, seed, device, epochs=120):
    x, target = _teacher_data(episodes, batcher, bases, device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        teacher = DynamicsPredictor(P.RANK, {"hidden": 128, "dropout": 0.0}, P.HORIZONS)
    teacher.to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=40, gamma=0.5)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        order = rng.permutation(len(episodes))
        epoch_error = torch.zeros((), device=device)
        for start in range(0, len(order), 64):
            idx = torch.as_tensor(order[start:start + 64], device=device)
            batch = {k: v[idx] for k, v in x.items()}
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(teacher(batch), target[idx])
            loss.backward()
            opt.step()
            epoch_error += loss.detach() * len(idx)
        schedule.step()
        if epoch == 0 or (epoch + 1) % 40 == 0:
            print(f"PaFu auxiliary reader epoch {epoch+1}/{epochs}, train coefficient MSE "
                  f"{epoch_error.item()/len(episodes):.6g}", flush=True)
    return teacher.eval().requires_grad_(False)


@torch.inference_mode()
def _select_attention(teacher, episodes, device):
    selections = []
    for e in episodes:
        kept = []
        for clock in range(P.R, e.q + 1):
            arrival = clock - P.R
            pool = kept + [arrival]
            if len(pool) <= P.B:
                kept = pool
                continue
            keys = torch.from_numpy(e.p[pool]).to(device)
            query = torch.from_numpy(e.p[clock:clock + 1]).to(device)
            weights = pooling_attention(teacher, keys[None], query)[0].cpu().tolist()
            kept = update("attention", kept, arrival, clock, P.R, {}, None, dict(zip(pool, weights)), None)
        selections.append(kept)
    return selections


@torch.inference_mode()
def _select_surprise(episodes, model, batcher, bases):
    device = next(model.parameters()).device
    horizon = P.HORIZONS[0]
    out_basis = torch.from_numpy(bases["out_basis"]).to(device)
    mean = torch.from_numpy(bases["target_mean"][0]).to(device)
    kept = [[] for _ in episodes]
    scores = [{} for _ in episodes]
    pending = {}
    for clock in range(max(e["query_frame"] for e in episodes) + 1):
        for i, forecast in pending.pop(clock, ()):
            observed = batcher.std[episodes[i]["id"]][clock]
            scores[i][clock] = float(np.square(forecast - observed).mean())
        if clock >= P.R:
            arrival = clock - P.R
            for i, e in enumerate(episodes):
                if clock <= e["query_frame"]:
                    pool = kept[i] + [arrival]
                    available = {t: scores[i].get(t, -np.inf) for t in pool}
                    kept[i] = update("prediction_surprise", kept[i], arrival, clock, P.R, {}, None, available, None)
                    for t in pool:
                        if t not in kept[i]:
                            scores[i].pop(t, None)
        if clock < P.R - 1:
            continue
        issuing = [i for i, e in enumerate(episodes) if clock + horizon <= e["query_frame"] - P.R]
        if not issuing:
            continue
        times = np.arange(clock - P.R + 1, clock + 1)
        present, held, current = [], [], []
        for i in issuing:
            e = episodes[i]
            a = e["actions"]
            previous = a[np.maximum(times - 1, 0)].copy()
            previous[times == 0] = 0  # No control precedes the first frame.
            present.append(np.concatenate([batcher.p[e["id"]][times], previous], axis=-1))
            held.append(np.tile(a[clock - 1], (max(P.HORIZONS), 1)))
            current.append(batcher.std[e["id"]][clock])
        x = torch.from_numpy(np.stack(present)).to(device)
        future = torch.from_numpy(np.stack(held)).to(device)
        slots = x.new_zeros((len(issuing), P.B, P.RANK + 3))
        mask = x.new_zeros((len(issuing), P.B))
        coeff = model(x, slots, mask, future)[:, 0]
        forecasts = (torch.from_numpy(np.stack(current)).to(device) + mean + coeff @ out_basis.T).cpu().numpy()
        pending[clock + horizon] = list(zip(issuing, forecasts))
    return kept


@torch.inference_mode()
def _predict(episodes, kept, model, batcher, bases):
    device = next(model.parameters()).device
    present, slots, mask, future, current, _ = batcher.tensors(list(zip(episodes, kept)))
    coeff = model(present.to(device), slots.to(device), mask.to(device), future.to(device))
    return P.decode(coeff.cpu(), current, bases).numpy()


def run_other_baselines(methods, train_eps, val_eps, model, batcher, bases, seed, device="cpu"):
    methods = tuple(methods)
    if set(methods) - set(OTHER_METHODS):
        raise ValueError(f"Unknown PushT policies: {set(methods) - set(OTHER_METHODS)}")
    selected = {}
    if any(name in ATTENTION_METHODS for name in methods):
        teacher = _train_attention_teacher(train_eps, batcher, bases, seed, device)
        train = _views(train_eps, batcher, future=P.HORIZONS[0])
        observed = _views(val_eps, batcher)
        if "pafu_kv_aux" in methods:
            student, log = pafu.train(teacher, train, seed, device)
            print(f"PaFu write-once training: {log}", flush=True)
            selected["pafu_kv_aux"] = pafu.select(student, observed, device)
        if "pafu_kv_repo_aux" in methods:
            student, log = pafu_repo.train(teacher, train, seed, device)
            print(f"PaFu rescoring training: {log}", flush=True)
            selected["pafu_kv_repo_aux"] = pafu_repo.select(student, observed)
        if "aux_attention" in methods:
            selected["aux_attention"] = _select_attention(teacher, observed, device)
        if "pafu_teacher_top2" in methods:
            privileged = _views(val_eps, batcher, future=P.HORIZONS[0])
            selected["pafu_teacher_top2"] = pafu.teacher_select(teacher, privileged, device)
    if "prediction_surprise" in methods:
        selected["prediction_surprise"] = _select_surprise(val_eps, model, batcher, bases)
    if "keep_first" in methods:
        selected["keep_first"] = [list(range(min(P.B, e["query_frame"] - P.R + 1))) for e in val_eps]
    if "weaver_sparse" in methods:
        selected["weaver_sparse"] = [weaver_sparse(range(e["query_frame"] - P.R + 1)) for e in val_eps]
    return {name: (_predict(val_eps, selected[name], model, batcher, bases), selected[name]) for name in methods}


def run_other_baseline(method, train_eps, val_eps, model, batcher, bases, seed, device="cpu"):
    return run_other_baselines([method], train_eps, val_eps, model, batcher, bases, seed, device)[method]
