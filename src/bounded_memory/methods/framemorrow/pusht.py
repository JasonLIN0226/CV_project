"""FrameMorrow on PushT with the released selector and a +12 continuation.

The selector scores the complete history at query time or the three resident
candidates at each online eviction. The online selector sees executed actions.
The full-history selector receives the planned actions at the query. Selection
uses the best held-out training-family listwise loss, checkpointed per epoch.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ...environments.pusht.train_pusht_cog_predictor import B, HORIZONS, R
from .gate import _collate, _loss, _student_kwargs
from .reference import FrameMorrow, SelectorConfig, teacher_scores


HORIZON = max(HORIZONS)


def _condition(e, t, variant, horizon=HORIZON):
    if variant == "published":
        return e.actions[t:t + horizon]
    past = e.actions[max(0, t - horizon):t]
    return np.concatenate([np.zeros((horizon - len(past), 2), np.float32), past])


def _tuple(e, v, t, variant, rng=None, subset=False, horizon=HORIZON):
    eligible = np.arange(t - R + 1)
    history = v[:len(eligible)]
    if subset:  # the pool an online policy would hold: the arriving frame and two older ones
        older = rng.choice(eligible[:-1], size=B, replace=False)
        eligible = np.sort(np.concatenate([older, eligible[-1:]]))
        history = v[eligible]
    return {"history": history, "times": eligible, "recent": v[t - R + 1:t + 1],
            "condition": _condition(e, t, variant, horizon), "future": v[t + 1:t + 1 + horizon]}


def train(train_episodes, visual, seed, device, variant="published", epochs=10, batch=64, lr=1e-4,
          hidden=512, layers=4, heads=8, horizon=HORIZON, checkpoint=None, tag=None):
    """`visual` maps episode id -> [T, Dv] frozen visual features. The predictor is never used."""
    if variant not in ("published", "online"):
        raise ValueError(variant)
    rng = np.random.default_rng(seed)
    pairs = sorted({e.pair for e in train_episodes})
    held = set(rng.permutation(pairs)[:max(1, len(pairs) // 10)].tolist())  # 90:10 by scene pair
    fit = [e for e in train_episodes if e.pair not in held]
    val = [e for e in train_episodes if e.pair in held]
    index = [(e, t) for e in fit for t in range(R + B, e.q + 1)]
    val_rng = np.random.default_rng(seed + 1)
    val_rows = [_tuple(e, visual[e.id], t, variant, val_rng, subset=(variant == "online" and i % 2 == 1),
                       horizon=horizon)
                for i, (e, t) in enumerate((e, t) for e in val for t in range(R + B, e.q + 1))]
    dim = visual[train_episodes[0].id].shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        selector = FrameMorrow(SelectorConfig(visual_dim=dim, condition_dim=2, hidden_dim=hidden, layers=layers,
                                              heads=heads, ffn_dim=4 * hidden, queries=4, modality="action"))
    selector = selector.to(device)
    opt = torch.optim.AdamW(selector.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.999))
    per_epoch = math.ceil(len(index) / batch)
    updates = per_epoch * epochs
    warmup = max(1, math.ceil(updates * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * min(1, (s - warmup) / max(1, updates - warmup)))))

    @torch.inference_mode()
    def validate():
        selector.eval()
        total = 0.0
        for i in range(0, len(val_rows), 256):
            rows = val_rows[i:i + 256]
            total += float(_loss(selector, _collate(rows, device))["listwise"]) * len(rows)
        return total / len(val_rows)

    best, best_state, history = math.inf, None, []
    configuration = dict(tag=tag, seed=seed, variant=variant, epochs=epochs, batch=batch, lr=lr,
                         hidden=hidden, layers=layers, heads=heads, horizon=horizon, dim=dim,
                         tuples=len(index), device=torch.device(device).type)
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            if state["configuration"] != configuration:
                raise ValueError(f"incompatible FrameMorrow checkpoint: {checkpoint}")
            selector.load_state_dict(state["selector"])
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            rng.bit_generator.state = json.loads(state["sampler"])
            history, best_state = state["history"], state["best_state"]
            best = min(history)
    for epoch in range(len(history), epochs):
        selector.train()
        order = rng.permutation(len(index))
        for i in range(per_epoch):
            rows = []
            for j in order[i * batch:(i + 1) * batch]:
                e, t = index[j]
                rows.append(_tuple(e, visual[e.id], t, variant, rng, subset=(variant == "online" and rng.random() < 0.5),
                                   horizon=horizon))
            opt.zero_grad(set_to_none=True)
            loss = _loss(selector, _collate(rows, device))["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(selector.parameters(), 1.0, error_if_nonfinite=True)
            opt.step(); sched.step()
        listwise = validate()
        history.append(listwise)
        if listwise < best:
            best, best_state = listwise, copy.deepcopy(selector.state_dict())
        if checkpoint is not None:
            temporary = checkpoint.with_suffix(f".{os.getpid()}.tmp")
            torch.save(dict(configuration=configuration, selector=selector.state_dict(), optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(), sampler=json.dumps(rng.bit_generator.state),
                            history=history, best_state=best_state), temporary)
            temporary.replace(checkpoint)
            print(f"FrameMorrow {variant} seed {seed}, epoch {epoch + 1}/{epochs}, dev listwise {listwise:.6f}", flush=True)
    selector.load_state_dict(best_state)
    return selector.eval(), {"variant": variant, "tuples_per_epoch": len(index), "updates": updates,
                             "held_out_pairs": len(held), "held_out_listwise": history,
                             "best_epoch": int(np.argmin(history)) + 1,
                             "parameters": sum(p.numel() for p in selector.parameters())}


@torch.inference_mode()
def select_published(selector, episodes, visual, device, chunk=128, horizon=HORIZON):
    """Top-B over the whole eligible history at the query, as in the paper."""
    out = []
    for i in range(0, len(episodes), chunk):
        eps = episodes[i:i + chunk]
        rows = [_tuple(e, visual[e.id], e.q, "published", horizon=horizon) for e in eps]
        batch = _collate(rows, device, with_future=False)
        times = pad_sequence([torch.as_tensor(r["times"], dtype=torch.float32) for r in rows], batch_first=True).to(device)
        chosen, _ = selector.select(batch["history"], batch["recent"], batch["condition"], times, k=B,
                                    history_mask=batch["history_mask"], recent_mask=batch["recent_mask"],
                                    condition_mask=batch["condition_mask"])
        out.extend(sorted(int(r["times"][j]) for j in idx.tolist()) for idx, r in zip(chosen, rows))
    return out


@torch.inference_mode()
def select_online(selector, episodes, visual, device, horizon=HORIZON):
    """Irrevocable replay: at each arrival the selector ranks the three residents and the lowest is dropped."""
    kept = {e.id: [] for e in episodes}
    for t in range(R, max(e.q for e in episodes) + 1):
        live = [e for e in episodes if e.q >= t]
        full, rows = [], []
        for e in live:
            pool = kept[e.id] + [t - R]
            if len(pool) <= B:
                kept[e.id] = pool
                continue
            v = visual[e.id]
            rows.append({"history": v[pool], "recent": v[t - R + 1:t + 1], "condition": _condition(e, t, "online", horizon)})
            full.append((e, pool))
        if not rows:
            continue
        scores = selector(**_student_kwargs(_collate(rows, device, with_future=False))).cpu().numpy()
        for (e, pool), s in zip(full, scores):
            evict = min(range(len(pool)), key=lambda j: (s[j], pool[j]))
            kept[e.id] = [f for j, f in enumerate(pool) if j != evict]
    return [sorted(kept[e.id]) for e in episodes]


@torch.inference_mode()
def select_teacher(episodes, visual, device, horizon=HORIZON):
    """Diagnostic: top-B by the teacher's own future-similarity score (reads the realised future)."""
    out = []
    for e in episodes:
        row = _tuple(e, visual[e.id], e.q, "published", horizon=horizon)
        batch = _collate([row], device)
        s = teacher_scores(batch["history"], batch["future"]).cpu().numpy()[0]
        out.append(sorted(np.argsort(-s, kind="stable")[:B].tolist()))
    return out
