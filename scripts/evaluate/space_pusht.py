"""Adapt the official SPACE controller to the frozen two-slot PushT reader."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as nnf
from space.config import ControllerConfig
from space.controller import SpaceController
from space.memory import stable_video_seed, counter_uniform
from space.slow_basis import fit_slow_predictive_basis, predictive_state_signatures
from space.utility import UtilityBank, RetrievalDistribution, standardized_relative_targets

from scripts.evaluate.space_pusht_inputs import FIRST, load
from scripts.evaluate.space_pusht_check import verify_dependency

SEEDS = (17, 29, 43)
R = 32
REFERENCE = 20260813
KEEP = np.array([[1, 2], [0, 2], [0, 1]])
ARMS = {"space_paper": ("paper", 16), "space_code": ("code", 16),
        "space_short": ("paper", 2), "reservoir": (None, None)}


def draws(rows, clocks, seed, mode="paper"):
    def choose(key, t):
        if mode == "code":
            return min(2, int(3 * counter_uniform(key, t, 100)))
        if mode != "paper":
            raise ValueError(mode)
        if counter_uniform(key, t, 0) > 2 / (t - 4 + 1):
            return 2
        return min(1, int(2 * counter_uniform(key, t, 1)))

    keys = [stable_video_seed(f"row-{int(row)}", seed) for row in rows]
    return np.array([[choose(k, t) for t in clocks] for k in keys], dtype=np.int64)


def pool_at(pair, t):
    arrival = np.broadcast_to(np.asarray(t) - 4, pair.shape[:-1])
    return np.concatenate([pair, arrival[..., None]], axis=-1)


def features(source, rows, times, pool, forecasts):
    clock = np.broadcast_to(times, rows.shape)
    local = source.obs(rows, clock[:, None] - np.arange(3, -1, -1), times).mean(1)
    evicted = source.obs(rows, pool, times)
    ages = np.log1p(clock[:, None] - pool).astype(np.float32)
    return torch.from_numpy(np.concatenate([
        forecasts.reshape(len(rows), 3, -1), evicted,
        np.broadcast_to(local[:, None], evicted.shape), ages[..., None]], axis=-1))


class Index:
    """Batch the two top-k searches and reuse normalized train-only features."""
    def __init__(self, bank):
        self.actions = bank._normalize(bank.features)
        self.states = nnf.normalize(self.actions.mean(1), dim=-1)
        self.cost = bank.relative_costs

    def retrieve(self, query):
        q = UtilityBank._normalize(query)
        scores = nnf.normalize(q.mean(1), dim=-1) @ self.states.T
        selected = scores.topk(32, dim=-1).indices
        vicinity = self.actions[selected].flatten(1, 2)
        top = torch.bmm(q, vicinity.transpose(1, 2)).topk(32, dim=-1)
        values = self.cost[selected].flatten(1)
        values = torch.gather(values, 1, top.indices.flatten(1)).view_as(top.values)
        return [RetrievalDistribution(*x) for x in zip(values.mean(-1),
                values.std(dim=-1, unbiased=True) / 32**.5, top.values.mean(-1))]


def train_paths(source):
    rows = source.train
    stop = source.q[rows]
    if min(stop) < FIRST + R - 1:
        raise ValueError("Need at least 32 forecasts per training episode")
    rng = np.random.default_rng(REFERENCE)
    anchors = rng.integers(FIRST, stop - R + 2)
    clocks = range(FIRST, int(stop.max()) + 1)
    choices = draws(rows, clocks, 0)
    traces = np.zeros((len(rows), len(clocks), 2, 128), np.float32)
    pairs = np.tile([0, 1], (len(rows), 1))
    anchored = np.full((len(rows), 3), -1)
    for j, t in enumerate(clocks):
        active = np.flatnonzero(t <= stop)
        pool = pool_at(pairs, t)
        anchored[t == anchors] = pool[t == anchors]
        pairs = np.take_along_axis(pool, KEEP[choices[:, j]], axis=1)
        traces[active, j] = source.predict(rows[active], t, pairs[active])
    if anchored.min() < 0:
        raise ValueError("Missing anchor")
    seq = torch.from_numpy(traces)
    groups = [[s[:int(end)-FIRST+1, h] for h in range(2)] for s, end in zip(seq, stop)]
    basis = fit_slow_predictive_basis(groups, rank=32, short_lag=1, long_lag=32)
    fifo = anchors[:, None] - np.array([6, 5, 4])
    return (np.tile(rows, 2), np.tile(anchors, 2), np.concatenate([fifo, anchored]),
            basis, int((stop - FIRST + 1).sum()))


def rollouts(source, rows, anchors, pool, first):
    """Read only training rows from the shared frozen table for later decisions."""
    if not np.isin(rows, source.train).all() or np.any(anchors + R - 1 > source.q[rows]):
        raise ValueError("Invalid training anchor")
    clocks = range(FIRST, int(source.q[rows].max()) + 1)
    i = np.arange(len(rows))
    times = anchors[:, None] + np.arange(R)
    modes = ("paper", "code")
    plans = {k: draws(rows, clocks, REFERENCE, k)[i[:, None], times-FIRST] for k in modes}
    labels = {k: np.empty((len(rows), R, 3), dtype=np.float32) for k in modes}
    pairs = {k: pool[:, KEEP] for k in modes}
    for t in clocks:
        active = np.flatnonzero((anchors <= t) & (t < anchors+R))
        if not len(active):
            continue
        table = torch.load(source.pack.parent / "costs" / f"{t}.pt", map_location="cpu",
                           weights_only=True).numpy()
        for k in modes:
            advance = active[anchors[active] < t]
            if len(advance):
                drops = plans[k][advance, t-anchors[advance]]
                memory = pool_at(pairs[k][advance], t)
                pairs[k][advance] = np.take_along_axis(memory, KEEP[drops][:, None, :], axis=2)
            left, right = pairs[k][active].transpose(2, 0, 1)
            cols = right*(right-1)//2 + left
            labels[k][active, t-anchors[active]] = table[rows[active, None], cols].mean(-1)
    for values in labels.values():
        np.testing.assert_allclose(values[:, 0], first, rtol=0, atol=5e-5)
    return {k: v.mean(1) for k, v in labels.items()}, plans["paper"][:, 0]


def prepare(source, checkpoint):
    start = perf_counter()
    rows, times, pool, basis, calls = train_paths(source)
    pred = source.predict(rows, times, pool[:, KEEP])
    loss = source.loss(rows, times, pred).mean(-1)
    data = features(source, rows, times, pool, pred)
    costs, fallback = rollouts(source, rows, times, pool, loss)
    indices, scales, targets = {}, {}, {}
    for key, value in costs.items():
        y, one, longer = standardized_relative_targets(
            torch.from_numpy(loss), torch.from_numpy(value), torch.from_numpy(fallback))
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite utility")
        scales[key] = [one, longer]
        targets[key] = y
        indices[key] = Index(UtilityBank(data, y))
    torch.save(dict(features=data, targets=targets, basis=asdict(basis),
                    rows=rows.tolist(), times=times.tolist(), pool=pool.tolist()), checkpoint)
    size = sum(x.numel()*x.element_size() for x in
               (indices["paper"].actions, indices["paper"].states, targets["paper"], basis.basis))
    meta = dict(implementation=verify_dependency(), states=len(rows), bytes=size,
                train_calls=calls + len(rows)*3, train_s=perf_counter()-start,
                shared_cost_lookups_per_variant=len(rows)*R*3, scales=scales,
                per_episode_anchors=1, original_reader=source.meta["reader_sha256"])
    return basis, indices, meta


def deploy(source, actor, index, basis, warmup):
    rows = source.val
    final = source.q[rows]
    clocks = range(FIRST, int(final.max())+1)
    paths = np.full((len(rows), len(clocks), 2), -1, np.int64)
    pairs = np.tile([0, 1], (len(rows), 1))
    counter = draws(rows, clocks, actor)
    controlled = index is not None
    if controlled:
        cfg = ControllerConfig(warmup=warmup)
        controllers = [SpaceController(cfg) for _ in rows]
    eligible = decisions = overrides = admitted = 0
    start = perf_counter()
    for j, t in enumerate(clocks):
        active = np.flatnonzero(t <= final)
        pool = pool_at(pairs[active], t)
        drop = counter[active, j].copy()
        if controlled:
            pred = source.predict(rows[active], t, pool[:, KEEP])
            dist = index.retrieve(features(source, rows[active], t, pool, pred))
            sig = predictive_state_signatures(torch.from_numpy(pred).flatten(0, 1), basis)
            sig = sig.unflatten(0, (len(active), 3))
            for k, row in enumerate(active):
                ctrl = controllers[row]
                eligible += int(ctrl.warmed_up)
                decision = ctrl.decide(sig[k], dist[k], reservoir_action=int(drop[k]),
                                       uncertainty_multiplier=1.0)
                ctrl.commit(sig[k], decision)
                admitted += int(len(decision.admissible_actions) > 1)
                overrides += int(decision.override)
                drop[k] = decision.action
        pairs[active] = np.take_along_axis(pool, KEEP[drop], axis=1)
        paths[active, j] = pairs[active]
        decisions += len(active)
    info = dict(runtime_s=perf_counter()-start, decisions=decisions, overrides=overrides,
                eligible=eligible, admissible=admitted, warmup=warmup,
                candidate_calls=3*decisions if controlled else 0)
    return paths, info


def evaluate(source, paths):
    """Read observations of the future only after all online writes are final."""
    rows = source.val
    i, j = np.where(paths[:, :, 0] >= 0)
    t = FIRST + j
    coeff = source.predict(rows[i], t, paths[i, j])
    errors = source.loss(rows[i], t, coeff).mean(-1)
    count = source.q[rows] - FIRST
    if not np.array_equal(np.bincount(i), count+1) or count.min() < 1:
        raise ValueError("Bad evaluation clocks")
    terminal = t == source.q[rows[i]]
    earlier = np.bincount(i[~terminal], weights=errors[~terminal])/count
    return np.column_stack([errors[terminal], earlier])


@torch.inference_mode()
def run(args):
    verify_dependency()
    source = load(args.data_root, args.work, args.version, args.reader)
    check = source.validate()
    directory = Path(args.version) / f"reader_{args.reader}"
    work = args.artifacts / directory
    out = args.out / directory
    for folder in (work, out):
        folder.mkdir(parents=True, exist_ok=True)
    if any((out/f"actor_{a}.json").exists() for a in SEEDS):
        raise FileExistsError("Preserve previous fits")
    basis, indices, meta = prepare(source, work/"bank.pt")
    meta["bank_sha256"] = sha256((work/"bank.pt").read_bytes()).hexdigest()
    print("Bank", meta, flush=True)
    for actor in SEEDS:
        records, details = {}, {}
        for arm in ("reservoir", "space_paper", "space_code", "space_short"):
            which, warmup = ARMS[arm]
            pairs, summary = deploy(source, actor, indices.get(which), basis, warmup)
            if which and not np.array_equal(pairs[:, :warmup], records["reservoir"][:, :warmup]):
                raise ValueError("Override before warmup")
            records[arm], details[arm] = pairs, summary
        scores = {k: evaluate(source, p).tolist() for k,p in records.items()}
        if not all(np.isfinite(s).all() for s in scores.values()):
            raise ValueError("Nonfinite losses")
        np.savez_compressed(work/f"paths_{actor}.npz", **records)
        obj = dict(**source.meta, actor=actor, ids=source.ids[source.val].tolist(),
                   family=source.family[source.val].tolist(), arms=scores, details=details,
                   bank=meta, validation_check=check, job=os.environ.get("SLURM_JOB_ID"),
                   script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        path = out / f"actor_{actor}.json"
        path.with_suffix(".tmp").write_text(json.dumps(obj, allow_nan=False)+"\n")
        path.with_suffix(".tmp").replace(path)
        print(actor, {k: v["overrides"] for k,v in details.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "work", "artifacts", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--version", choices=("v5b", "v5c"), required=True)
    parser.add_argument("--reader", type=int, choices=SEEDS, required=True)
    run(parser.parse_args())
