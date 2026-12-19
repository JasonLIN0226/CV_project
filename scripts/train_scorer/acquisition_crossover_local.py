"""Independent, matched local A6 continuations using the frozen development design."""
import argparse
import copy
import fcntl
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.prepare_data import acquisition_crossover_local as S
from scripts.train_scorer import acquisition_pusht_mps as M
from scripts.train_scorer.acquisition_pusht_mps import X, A, F, timestamp

W, T = X.W, X.T
OUT = S.ROOT / "runs" / S.LOCAL
ARGS = SimpleNamespace(work=S.DATA, out=S.ROOT / "runs" / S.BASE)
CPU = torch.device("cpu")


def read(file):
    return json.loads(file.read_text())


def ce_fit(model, x, labels, seed, pools, start_pass):
    device = x.device
    model.train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(start_pass):
        torch.randperm(len(x), generator=gen)
    actual = steps = 0
    start = timestamp(device)
    while actual < pools:
        order = torch.randperm(len(x), generator=gen)[:pools-actual].to(device)
        for ix in order.split(1024):
            score = model(x.index_select(0, ix))
            loss = -(labels.index_select(0, ix)*score.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            if steps in (50, 500) or steps % 5000 == 0:
                print("CE", steps, loss.item(), timestamp(device)-start, flush=True)
        actual += len(order)
    if actual != pools or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid CE fit")
    model.eval().requires_grad_(False)
    return steps


def design(d, states, device):
    return torch.cat([A.features(d, s[:, 0], s[:, 1], s[:, 2:]) for s in states.split(4096)]).to(device)


def supervise(d, held, seed, device):
    start = timestamp(device)
    rng = np.random.default_rng(seed)
    model, pools, sizes, updates = None, [], [], 0
    for rnd in range(3):
        pools.append(torch.as_tensor(W.sample(d, model, rng)))
        states = torch.cat(pools)
        r, t, i, j, a = states.T
        if not ((r >= 0) & (r < len(d["q"])) & (i >= 0) & (i < j) & (j < a)
                & (a == t-A.R) & (t <= d["q"][r])).all():
            raise ValueError("Invalid CE pool")
        labels = F.targets(held, states)
        torch.manual_seed(seed)
        model = F.R.Scorer().to(device)
        updates += ce_fit(model, design(d, states, device), labels.to(device), seed, 30*len(states), 0)
        model = model.cpu()
        sizes.append(len(states))
        print("B0 round", rnd+1, len(states), timestamp(device)-start, flush=True)
    meta = dict(seconds=timestamp(device)-start, sizes=sizes, updates=updates,
                pool_sha256=X.digest(states), label_sha256=X.digest(labels))
    return model, states, meta


def restore_arm(path, name, signature):
    meta = read(path / (name+".json"))
    if meta["signature"] != signature or A.sha(path / (name+".pt")) != meta["entry"]["sha256"]:
        raise ValueError("Existing local checkpoint mismatch")
    model = F.R.Scorer()
    model.load_state_dict(A.load(path / (name+".pt"), CPU))
    return meta["entry"], model.eval().requires_grad_(False)


def save_arm(path, name, signature, model, entry):
    target = path / (name+".pt")
    F.atomic_save(model.cpu().state_dict(), target)
    entry["sha256"] = A.sha(target)
    X.write_json(path / (name+".json"), dict(signature=signature, entry=entry))
    print("Completed", name, entry["seconds"], flush=True)


def fit(d, costs, seed, path, device, signature):
    q = d["q"]
    held = {o: X.held_costs(q, costs, o == "mixed") for o in X.OBJECTIVES}
    packed = {k: d[k].to(device) for k in ("q", "p", "actions")}
    on_device = {k: v.to(device) for k, v in costs.items()}
    prefix = 2*sum(len(ix)*(int(q[ix].max())-F.FIRST+1) for ix in torch.arange(len(q)).split(128))
    logs, models = {}, {}
    for source in X.OBJECTIVES:
        name = f"{source}_B0"
        if (path / (name+".json")).exists():
            info, initial = restore_arm(path, name, signature)
            states = A.load(path / f"{source}_states.pt", CPU)
            if X.digest(states) != info["pool_sha256"]:
                raise ValueError("Changed supervised training rows")
        else:
            initial, states, info = supervise(d, held[source], seed, device)
            F.atomic_save(states, path / f"{source}_states.pt")
            save_arm(path, name, signature, initial, info)
        logs[name], models[name] = info, initial
        teacher = dict(train=len(q), scored_training_pools=30*sum(info["sizes"]), scored_prefix_pools=prefix)
        match = X.budget(teacher, max(costs))
        for target in X.OBJECTIVES:
            labels = F.targets(held[target], states)
            if (X.digest(labels) == info["label_sha256"]) != (source == target):
                raise ValueError("Unexpected continuation labels")
            for method in ("CE", "DP"):
                name = f"{source}_{target}_{method}"
                if (path / (name+".json")).exists():
                    logs[name], models[name] = restore_arm(path, name, signature)
                    continue
                model = copy.deepcopy(initial)
                model.load_state_dict(A.load(path / f"{source}_B0.pt", CPU))
                if any(not torch.equal(x, y) for x, y in zip(initial.parameters(), model.parameters())):
                    raise ValueError("Starting weights changed")
                print("Begin", name, flush=True)
                model.to(device)
                if method == "CE":
                    stamp = timestamp(device)
                    steps = ce_fit(model, design(d, states, device), labels.to(device), seed, match["pools"], 30)
                    entry = dict(seconds=timestamp(device)-stamp, updates=steps, label_sha256=X.digest(labels),
                                 pool_sha256=X.digest(states), **match)
                else:
                    entry = M.refine(model, M.ExactBatch(packed, on_device, target == "mixed"), seed)
                    entry["actual_mac"] = match["target_mac"]
                entry["initial_sha256"] = info["sha256"]
                save_arm(path, name, signature, model, entry)
                logs[name], models[name] = entry, model
    if (path / "cold_DP.json").exists():
        logs["cold_DP"], models["cold_DP"] = restore_arm(path, "cold_DP", signature)
    else:
        torch.manual_seed(seed)
        cold = F.R.Scorer().to(device)
        entry = M.refine(cold, M.ExactBatch(packed, on_device, False), seed)
        save_arm(path, "cold_DP", signature, cold, entry)
        logs["cold_DP"], models["cold_DP"] = entry, cold
    return logs, models


def run(task, device):
    version, seed = W.TASKS[task]
    path = S.DATA / device.type / version / f"reader_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    report = OUT / device.type / version / f"crossover_{seed}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    checked = read(OUT / f"parity_{device.type}_3.json")
    if (checked["assets"] != A.sha(OUT / "assets.json") or checked["core"] != A.sha(Path(M.__file__))
            or checked["script"] != A.sha(S.ROOT / "tests/pusht/test_acquisition_local.py")
            or [r["variant"] for r in checked["checks"]] != ["v5b", "v5c"]
            or any(r["device"] != device.type or r["torch"] != str(torch.__version__) for r in checked["checks"])):
        raise ValueError("Matched local verification required")
    fitting = True

    def guard(event, params):
        if fitting:
            T.C.guard(event, params)
            if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
                if "validation" in Path(os.fsdecode(params[0])).name and not str(params[0]).endswith((".py", ".pyc")):
                    raise PermissionError("No development targets during training")
        else:
            A.block_private(event, params)

    sys.addaudithook(guard)
    with (path / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report.exists():
            raise FileExistsError(report)
        root = S.DATA / T.SOURCE / version
        d, terminal, b, base, adapter, _, prior = W.restore(S.DATA, version, seed, CPU)
        frozen = [p.clone() for m in (base, adapter) for p in m.parameters()]
        y, receipt = X.targets(ARGS, version, "train", d, CPU)
        signature = dict(variant=version, seed=seed, selector=A.SEEDS[seed], gpu=device.type, torch=str(torch.__version__),
                         host=platform.machine(), train=receipt, origin=prior["origin"], frozen=prior["checkpoints"],
                         code={Path(p).name: A.sha(Path(p)) for p in
                               (__file__, M.__file__, X.__file__, W.__file__, T.__file__, A.__file__,
                                X.B.__file__, F.__file__, F.R.__file__)})
        print("Computing shared pair tables", version, seed, flush=True)
        costs, stats = X.tables(d, y, b, base, adapter, terminal)
        print("Verified training tables", stats, flush=True)
        logs, models = fit(d, costs, A.SEEDS[seed], path, device, signature)
        if any(p.requires_grad or not torch.equal(p, orig)
               for p, orig in zip([p for m in (base, adapter) for p in m.parameters()], frozen)):
            raise ValueError("Changed frozen world model")
        meta = dict(signature=signature, training_tables=stats, arms=logs, job=f"local-{os.getpid()}")
        del d, y, terminal, costs
        fitting = False
        val = A.load(root / "validation.pt", CPU)
        groups = read(root / "groups.json")
        y, dev = X.targets(ARGS, version, "validation", val, CPU)
        signed = read(OUT.parent / W.TRANSFER / version / f"transfer_{seed}.json")
        if signed["fit"] != prior or signed["families"] != groups or signed["validation_sha256"] != dev["input_sha256"]:
            raise ValueError("Changed evaluation data")
        ref, _ = A.terminal_table(val, b, base, adapter)
        costs, stats = X.tables(val, y, b, base, adapter, ref.mean(-1))
        results = {k: X.evaluate(model, val, costs) for k, model in models.items()}
        X.write_json(report, dict(fit=meta, families=groups, development=dev, scores=results,
                                  validation_tables=stats, evaluation_job=f"local-{os.getpid()}"))
        print("Complete", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--task", type=int, choices=range(6), required=True)
    args = parser.parse_args()
    run(args.task, torch.device(args.device))
