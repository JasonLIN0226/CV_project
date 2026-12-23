"""Refit the PushT A6 selectors after changing the frozen world model's training queries.

The caller fits/freezes one world model, runs fit on training data only, then
opens development data and calls tables and evaluate. The two loss tables are
shared across starts and training objectives. Each completed arm can resume
independently under the same model, data, code and training configuration.
"""
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_sampled as S

A, X, H, F = S.A, S.X, S.H, S.F
STARTS = ("terminal", "cold", "mixed")
SCHEDULES = ("mixed", "terminal")


def _arms(start, schedule):
    methods = ["DP", "imitate"]
    if start != "cold":
        methods.append("CE")
    if schedule == "mixed":
        methods.append("sampled")
    return [f"{start}_{schedule}_{method}" for method in methods]


SUITES = {start: [name for schedule in SCHEDULES for name in _arms(start, schedule)]
          for start in STARTS}
SUITES["core"] = _arms("terminal", "mixed") + _arms("cold", "mixed")
SUITES["all"] = [name for schedule in SCHEDULES for start in STARTS
                 for name in _arms(start, schedule)]


@torch.no_grad()
def tables(d, y, b, base, adapter):
    """Build observed-future costs for every legal post-eviction pair and query."""
    q = d["q"]
    rows = torch.arange(len(q), device=q.device)
    if set(y) != {"y", "squared"} or int(q.min()) <= F.FIRST:
        raise ValueError("Expected native all-query targets with earlier and final forecasts")
    torch.testing.assert_close(y["y"][rows, q], d["y"], atol=2e-4, rtol=1e-5)
    torch.testing.assert_close(y["squared"][rows, q], d["squared"])
    last, calls = A.terminal_table(d, b, base, adapter)
    err = X.T.verify(d, b, base, adapter, last, calls)
    observed, meta = X.tables(d, y, b, base, adapter, last.mean(-1))
    meta.update(terminal_check_calls=calls, terminal_check_error=err)
    return observed, meta


def _signature(d, y, b, base, adapter, actor):
    def hashes(tensors):
        return {name: X.digest(t) for name, t in tensors.items() if isinstance(t, torch.Tensor)}

    paths = [Path(p) for p in [__file__, S.__file__, *S.sources()]]
    return dict(actor=actor, device=torch.cuda.get_device_name(d["q"].device), torch=str(torch.__version__),
                train=hashes(d), clocks=hashes(y), basis=hashes(b), recent=hashes(base.state_dict()),
                adapter=hashes(adapter.state_dict()), code={p.name: A.sha(p) for p in paths})


def _load(folder, name, info, device):
    file = Path(folder) / f"{name}.pt"
    if A.sha(file) != info["sha256"]:
        raise ValueError(f"Changed selector {name}")
    net = F.R.Scorer()
    net.load_state_dict(A.load(file, "cpu"))
    return net.to(device).eval().requires_grad_(False)


def fit(d, y, b, base, adapter, actor, folder, suite="all"):
    """Train only on the native 2,880 streams. actor is the selector seed."""
    names = SUITES[suite]
    q = d["q"]
    device = q.device
    if len(q) != 2880 or device.type != "cuda" or set(d) != A.TRAIN_KEYS:
        raise ValueError("Require the original sanitized training split and a CUDA worker")
    if any(net.training or any(p.requires_grad for p in net.parameters()) for net in (base, adapter)):
        raise ValueError("Freeze the world model before fitting selectors")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signature = _signature(d, y, b, base, adapter, actor)
    stamp = folder / "selector_progress.json"
    logs = {}
    if stamp.exists():
        old = json.loads(stamp.read_text())
        if old["signature"] != signature:
            raise ValueError("Training signature changed on resume")
        logs = old["arms"]
        for name, record in logs.items():
            if A.sha(folder / f"{name}.pt") != record["sha256"]:
                raise ValueError(f"Changed selector {name}")

    def save(name, net, info):
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError(f"Nonfinite parameters for {name}")
        path = folder / f"{name}.pt"
        F.atomic_save(net.state_dict(), path)
        logs[name] = dict(**info, parameters=A.count(net), sha256=A.sha(path))
        X.write_json(stamp, dict(signature=signature, arms=logs))
        print("Saved selector", name, info["seconds"], flush=True)

    observed, obs = tables(d, y, b, base, adapter)
    data = {k: d[k] for k in H.I.INPUTS}
    imitation, ref = H.imitate(data, b, base, adapter)
    if obs["pairs"] != ref["pairs"] or obs["queries"] != ref["full_reference_calls"]:
        raise ValueError("Target comparison uses different legal memories or queries")
    order = torch.stack([torch.randperm(len(q), generator=torch.Generator().manual_seed(actor+1000*e))
                         for e in range(A.DP.EPOCHS)])
    check = S.exact_check()
    held = {s: X.held_costs(q, observed, s == "mixed") for s in SCHEDULES}
    prefix = 2*sum(len(ix)*(int(q[ix].max())-F.FIRST+1)
                   for ix in torch.arange(len(q), device=device).split(128))
    states = {}
    requested = []
    for name in names:
        source, target, method = name.split("_")
        warm = source + "_B0"
        if source != "cold" and source not in states:
            requested.append(warm)
            pool = folder / f"{source}_states.pt"
            if warm not in logs:
                model, samples, info = X.supervise(data, held[source], actor)
                F.atomic_save(samples, pool)
                save(warm, model, info)
            states[source] = A.load(pool, device)
            if X.digest(states[source]) != logs[warm]["pool_sha256"]:
                raise ValueError(f"Changed {source} supervised pools")
        requested.append(name)
        if name in logs:
            continue
        teacher = dict(train=len(q), scored_training_pools=0, scored_prefix_pools=0)
        if source == "cold":
            torch.manual_seed(actor)
            model = F.R.Scorer().to(device)
            initial = X.digest(torch.cat([p.detach().flatten() for p in model.parameters()]))
        else:
            model = _load(folder, warm, logs[warm], device)
            initial = logs[warm]["sha256"]
            teacher.update(scored_training_pools=30*sum(logs[warm]["sizes"]), scored_prefix_pools=prefix)
        match = X.budget(teacher, max(observed))
        if method == "CE":
            labels = F.targets(held[target], states[source])
            digest = X.digest(labels)
            if (digest == logs[warm]["label_sha256"]) != (source == target):
                raise ValueError("Supervised continuation label mismatch")
            start = A.timer(device)
            steps = X.ce_fit(model, data, states[source], labels, actor, match["pools"], 30)
            info = dict(seconds=A.timer(device)-start, updates=steps, label_sha256=digest,
                        pool_sha256=logs[warm]["pool_sha256"], **match)
        else:
            if method == "sampled":
                info = S.refine(model, data, observed, actor, order)
            else:
                costs = observed if method == "DP" else imitation
                info = X.refine(model, data, costs, target == "mixed", actor)
            info.update(actual_mac=match["target_mac"], warm_mac=match["warm_mac"])
        save(name, model, dict(initial_sha256=initial, **info))
    if _signature(d, y, b, base, adapter, actor) != signature:
        raise ValueError("Frozen model, data or training implementation changed")
    return dict(signature=signature, arms={name: logs[name] for name in requested},
                observed=obs, imitation=ref, order_sha256=X.digest(order), gradient_max_difference=check)


@torch.no_grad()
def evaluate(folder, fit, d, costs, y, b, base, adapter):
    """Score irreversible greedy deployments and the exact stochastic terminal risk."""
    data = {k: d[k] for k in H.I.INPUTS}
    q = data["q"]
    device = q.device
    rows = torch.arange(len(q), device=device)
    clocks = torch.arange(F.FIRST, int(q.max())+1, device=device)
    r, index = torch.where(clocks[None] <= q[:, None])
    t = clocks[index]
    ctx = A.context(data, r, t)
    recent = base(ctx)
    results = {}
    for name, info in fit["arms"].items():
        net = _load(folder, name, info, device)
        scores = X.evaluate(net, data, costs)
        # Recompute the two horizon losses separately in one forward pass on
        # the chronological post-deletion pairs, independent of the DP table.
        pools, last = X.W.rollout(data, rows, net)
        kept = torch.cat((pools[:, 1:, :2], last[:, None]), 1)[r, index]
        if not ((kept[:, 0] >= 0) & (kept[:, 0] < kept[:, 1]) & (kept[:, 1] <= t-A.R)).all():
            raise ValueError("Invalid online memory")
        mask = torch.ones_like(kept, dtype=torch.bool)
        pred = recent + adapter(ctx, A.slots(data, r, t, kept, mask), mask)
        mse = A.mse(pred, y["y"][r, t], y["squared"][r, t], b)
        at = mse.new_zeros((len(q), len(clocks), len(A.HORIZONS)))
        at[r, index] = mse
        final = at[rows, q-F.FIRST]
        early = (at.sum(1)-final)/(q-F.FIRST)[:, None]
        for metric, values in (("early", early), ("terminal", final)):
            torch.testing.assert_close(values.mean(-1), torch.tensor(scores[metric], device=device),
                                       atol=6e-5, rtol=1e-5)
            for j, horizon in enumerate(A.HORIZONS):
                scores[f"{metric}_{horizon}"] = values[:, j].tolist()
        results[name] = scores
    return results


def run(args):
    from scripts.train_scorer import query_shift_common as common

    training = True

    def guard(event, params):
        A.block_private(event, params)
        if training and event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
            filename = Path(os.fsdecode(params[0])).name
            if "validation" in filename or filename == "groups.json":
                raise PermissionError("No development inputs before selector freeze")

    sys.addaudithook(guard)
    device = torch.device("cuda")
    stage = "learned_" + args.suite
    d, y, b, base, adapter, actor, folder = common.load(args, "train", device)
    # Keep resumed runs device-specific if a preemptible task is moved.
    model_id = torch.cuda.get_device_name(device).replace(' ', '_').replace('/', '_')
    path = Path(folder) / stage / model_id
    path.mkdir(parents=True, exist_ok=True)
    if actor != A.SEEDS[X.W.TASKS[args.task][1]]:
        raise ValueError("Selector and world model seeds do not match the A6 protocol")
    with (path / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = fit(d, y, b, base, adapter, actor, path, args.suite)
        X.write_json(path / "fit.json", meta)
        del d, y, b, base, adapter
        training = False
        val, y, b, base, adapter, seed, root = common.load(args, "validation", device)
        if seed != actor or Path(root) != Path(folder) or len(val["q"]) != 96:
            raise ValueError("Expected the paired development split")
        for key, tensors in (("recent", base.state_dict()), ("adapter", adapter.state_dict()), ("basis", b)):
            if any(X.digest(tensors[k]) != digest for k, digest in meta["signature"][key].items()):
                raise ValueError(f"Changed {key} at evaluation")
        costs, stats = tables(val, y, b, base, adapter)
        scores = evaluate(path, meta, val, costs, y, b, base, adapter)
        metadata = dict(fit=meta, validation_tables=stats, diagnostics={}, device_folder=model_id)
        for name, record in scores.items():
            metadata["diagnostics"][name] = {k: record.pop(k) for k in ("kept", "factorized_changes")}
        common.save(args, stage, scores, metadata)
        print("Completed", stage, args.condition, args.task, len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(len(X.W.TASKS)), required=True)
    parser.add_argument("--condition", choices=("final", "balanced", "uniform", "exposure", "allpca"),
                        required=True)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    run(parser.parse_args())
