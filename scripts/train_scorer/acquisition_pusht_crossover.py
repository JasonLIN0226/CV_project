"""Transfer the B2b supervised-start × objective interaction to neutral A6 inputs."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_data import acquisition_pusht_crossover as P
from scripts.train_scorer import acquisition_pusht_warm as W
from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_continue import budget
from scripts.train_scorer.optimization_pusht_warm import write_json

A, T, F = W.A, W.T, W.F
OBJECTIVES = ("terminal", "mixed")


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def targets(args, version, split, d, device):
    root = args.work / T.SOURCE / version
    cache = args.work / args.out.name / version / f"{split}_clocks.pt"
    meta = json.loads((args.out / version / f"{split}_clocks.json").read_text())
    if (meta["input_sha256"] != A.sha(root / f"{split}.pt")
            or meta["basis_sha256"] != A.sha(root / "bases.pt")
            or meta["sha256"] != A.sha(cache) or meta["source_sha256"] != A.sha(Path(P.__file__))
            or meta["count"] != len(d["q"]) or meta["split"] != split or meta["version"] != version):
        raise ValueError("Changed query target package")
    y = A.load(cache, device)
    if set(y) != {"y", "squared"}:
        raise ValueError("Additional metadata in training targets")
    return y, meta


@torch.no_grad()
def tables(d, y, b, base, adapter, archived):
    """Materialize all legal pair losses. Reuse verified archived final costs."""
    q = d["q"]
    start = A.timer(q.device)
    end = int(q.max())
    costs, calls, worst = {}, 0, 0.
    for clock in range(F.FIRST, end+1):
        r = torch.where(q >= clock)[0]
        part = dict(q=torch.full_like(r, clock), p=d["p"][r], actions=d["actions"][r],
                    y=y["y"][r, clock], squared=y["squared"][r, clock])
        table, n = A.terminal_table(part, b, base, adapter)
        T.verify(part, b, base, adapter, table, n)
        calls += n
        cost = torch.zeros(len(q), table.shape[1], device=q.device)
        cost[r] = table.mean(-1)
        last = q == clock
        ref = archived[last, :cost.shape[1]]
        torch.testing.assert_close(cost[last], ref, atol=6e-5, rtol=1e-5)
        if last.any():
            worst = max(worst, float((cost[last]-ref).abs().max()))
            cost[last] = ref
        costs[clock] = cost
    if calls != sum(math.comb(t-A.R+2, 3) - 1 for t in q.tolist()):
        raise ValueError("Missing pair forecasts")
    return costs, dict(seconds=A.timer(q.device)-start, max_terminal_error=worst,
                       pairs=calls, queries=int((q-F.FIRST+1).sum()))


def held_costs(q, costs, mixed):
    held = {}
    next_cost = None
    for t in sorted(costs, reverse=True):
        loss = costs[t] * B.weights(q, t, mixed)[:, None]
        if next_cost is not None:
            loss = loss + next_cost[:, :loss.size(1)]
        held[t] = next_cost = loss
    return held


def logits(model, d, rows, clock):
    i, j, indices, branch = A.DP.geometry(clock, rows.device)
    t = d["q"][rows].clamp_max(clock)
    eligible = indices[None].minimum(t[:, None] - A.R)
    x = A.features(d, rows, t, eligible)
    return F.all_logits(model, x, i, j), branch


def risk(model, d, costs, rows, mixed):
    future = 0.
    q = d["q"][rows]
    for t in sorted(costs, reverse=True):
        scores, branch = logits(model, d, rows, t)
        post = costs[t][rows] * B.weights(q, t, mixed)[:, None] + future
        future = (scores.softmax(-1) * post[:, branch]).sum(-1)
    return future[:, 0]


def ce_fit(model, d, states, labels, seed, pools, start_pass):
    device = states.device
    x = torch.cat([A.features(d, s[:, 0], s[:, 1], s[:, 2:]) for s in states.split(4096)])
    model.train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(start_pass):
        torch.randperm(len(states), generator=gen)
    actual = steps = 0
    while actual < pools:
        order = torch.randperm(len(states), generator=gen)[:pools-actual].to(device)
        for ix in order.split(1024):
            loss = -(labels[ix]*model(x[ix]).log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
        actual += len(order)
    if actual != pools or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid CE fit")
    model.eval().requires_grad_(False)
    return steps


def supervise(d, held, seed):
    device = d["q"].device
    start = A.timer(device)
    rng = np.random.default_rng(seed)
    model, pools, sizes, updates = None, [], [], 0
    for rnd in range(3):
        pools.append(torch.as_tensor(W.sample(d, model, rng), device=device))
        states = torch.cat(pools)
        r, t, i, j, a = states.T
        if not ((r >= 0) & (r < len(d["q"])) & (i >= 0) & (i < j) & (j < a)
                & (a == t-A.R) & (t <= d["q"][r])).all():
            raise ValueError("Invalid CE pool")
        labels = F.targets(held, states)
        torch.manual_seed(seed)
        model = F.R.Scorer().to(device)
        updates += ce_fit(model, d, states, labels, seed, 30*len(states), 0)
        sizes.append(len(states))
        print("B0 round", rnd+1, len(states), A.timer(device)-start)
    meta = dict(seconds=A.timer(device)-start, sizes=sizes, updates=updates,
                pool_sha256=digest(states), label_sha256=digest(labels))
    return model, states, meta


def refine(model, d, costs, mixed, seed):
    device = d["q"].device
    start = A.timer(device)
    model.train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)
    rows = torch.arange(A.BATCH, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            risk(model, d, costs, rows, mixed).mean().backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        loss = risk(model, d, costs, rows, mixed).mean()
        loss.backward()
    history, updates = [], 0
    for epoch in range(A.DP.EPOCHS):
        gen = torch.Generator().manual_seed(seed + 1000 * epoch)
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(d["q"]), generator=gen).to(device).split(A.BATCH):
            rows.copy_(batch)
            graph.replay()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            updates += 1
            total.add_(loss.detach())
        history.append(total.item()*A.BATCH/len(d["q"]))
        if epoch % 5 == 0:
            print("DP", epoch+1, history[-1], A.timer(device)-start)
    if updates != 1350 or not np.isfinite(history).all():
        raise ValueError("Unexpected DP training")
    model.eval().requires_grad_(False)
    return dict(seconds=A.timer(device)-start, updates=updates, mse=history)


def fit(d, costs, seed, path):
    q = d["q"]
    held = {o: held_costs(q, costs, o == "mixed") for o in OBJECTIVES}
    prefix = 2*sum(len(ix)*(int(q[ix].max())-F.FIRST+1)
                   for ix in torch.arange(len(q), device=q.device).split(128))
    logs, models = {}, {}
    for source in OBJECTIVES:
        initial, states, info = supervise(d, held[source], seed)
        name = f"{source}_B0"
        warm = path / f"{name}.pt"
        F.atomic_save(initial.state_dict(), warm)
        F.atomic_save(states, path / f"{source}_states.pt")
        info["sha256"] = A.sha(warm)
        logs[name], models[name] = info, initial
        teacher = dict(train=len(q), scored_training_pools=30*sum(info["sizes"]), scored_prefix_pools=prefix)
        match = budget(teacher, max(costs))
        for target in OBJECTIVES:
            labels = F.targets(held[target], states)
            if (digest(labels) == info["label_sha256"]) != (source == target):
                raise ValueError("Unexpected training labels")
            for method in ("CE", "DP"):
                name = f"{source}_{target}_{method}"
                model = copy.deepcopy(initial)
                model.load_state_dict(A.load(warm, q.device))
                if A.sha(warm) != info["sha256"] or any(not torch.equal(x, y)
                        for x, y in zip(initial.parameters(), model.parameters())):
                    raise ValueError("Starting weights changed")
                if method == "CE":
                    stamp = A.timer(q.device)
                    steps = ce_fit(model, d, states, labels, seed, match["pools"], 30)
                    entry = dict(seconds=A.timer(q.device)-stamp, updates=steps, label_sha256=digest(labels),
                                 pool_sha256=digest(states), **match)
                else:
                    entry = refine(model, d, costs, target == "mixed", seed)
                    entry["actual_mac"] = match["target_mac"]
                file = path / f"{name}.pt"
                F.atomic_save(model.state_dict(), file)
                logs[name] = dict(**entry, initial_sha256=info["sha256"], sha256=A.sha(file))
                models[name] = model
                print("Completed", name, entry["seconds"])
    return logs, models


@torch.no_grad()
def evaluate(model, d, costs):
    q = d["q"]
    rows = torch.arange(len(q), device=q.device)
    pools, actual_mem = W.rollout(d, rows, model)
    mem = torch.arange(2, device=q.device).expand(len(q), -1)
    mass = torch.ones((len(q), 1), device=q.device)
    greedy = torch.zeros((len(q), 2), device=q.device)
    stochastic = torch.zeros_like(greedy)
    for t in sorted(costs):
        scores, branch = logits(model, d, rows, t)
        weights = torch.stack(((q == t).float(), (q > t)/(q-F.FIRST).clamp_min(1)), 1)
        old = F.pair_id(mem[:, 0], mem[:, 1])
        idx = scores[rows, old].argmax(1)
        chosen = branch[old, idx]
        i, j = F.pairs(t-A.R+1, q.device)
        mem = torch.where((q >= t)[:, None], torch.stack((i[chosen], j[chosen]), -1), mem)
        keep = pools[:, t+1-F.FIRST, :2] if t < max(costs) else actual_mem
        column = F.pair_id(keep[:, 0], keep[:, 1])
        greedy += costs[t][rows, column, None] * weights
        probs = scores.softmax(-1)*mass[..., None]
        mass = torch.zeros_like(costs[t])
        mass.scatter_add_(1, branch.flatten().expand(len(q), -1), probs.flatten(1))
        torch.testing.assert_close(mass.sum(1), torch.ones(len(q), device=q.device), atol=2e-5, rtol=0.)
        stochastic += (mass * costs[t]).sum(-1, keepdim=True) * weights
    for mixed in (False, True):
        val = risk(model, d, costs, rows, mixed)
        torch.testing.assert_close(val, stochastic.mean(1) if mixed else stochastic[:, 0], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(actual_mem, A.streaming(d, rows, model))
    different = (mem != actual_mem).any(1)
    return dict(terminal=greedy[:, 0].tolist(), early=greedy[:, 1].tolist(),
                mixed=greedy.mean(1).tolist(), stochastic=stochastic[:, 0].tolist(),
                kept=actual_mem.tolist(), factorized_changes=int(different.sum()))


def run(args):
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
    version, seed = W.TASKS[args.task]
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name()
    if "H200" not in gpu:
        raise RuntimeError("Use H200 for every continuation")
    root = args.work / T.SOURCE / version
    path = args.work / args.out.name / version / f"reader_{seed}"
    path.mkdir(exist_ok=True, parents=True)
    out = args.out / version / f"crossover_{seed}.json"
    with (path / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            raise FileExistsError(out)
        d, terminal, b, base, adapter, _, prior = W.restore(args.work, version, seed, device)
        frozen = [p.clone() for m in (base, adapter) for p in m.parameters()]
        y, receipt = targets(args, version, "train", d, device)
        signature = dict(variant=version, seed=seed, selector=A.SEEDS[seed], gpu=gpu, torch=str(torch.__version__),
                         train=receipt, origin=prior["origin"], frozen=prior["checkpoints"],
                         code={Path(p).name: A.sha(Path(p)) for p in
                               (__file__, W.__file__, T.__file__, A.__file__, B.__file__, F.__file__, F.R.__file__)})
        stamp = path / "fit.json"
        if stamp.exists():
            meta = json.loads(stamp.read_text())
            if meta["signature"] != signature:
                raise ValueError("Existing fit mismatch")
            models = {}
            for name, state in meta["arms"].items():
                file = path / f"{name}.pt"
                if A.sha(file) != state["sha256"]:
                    raise ValueError("Changed model")
                model = F.R.Scorer()
                model.load_state_dict(A.load(file, "cpu"))
                models[name] = model.to(device).eval().requires_grad_(False)
        else:
            costs, stats = tables(d, y, b, base, adapter, terminal)
            print("Verified training tables", stats)
            log, models = fit(d, costs, A.SEEDS[seed], path)
            torch.manual_seed(A.SEEDS[seed])
            cold = F.R.Scorer().to(device)
            cold_meta = refine(cold, d, costs, False, A.SEEDS[seed])
            F.atomic_save(cold.state_dict(), path / "cold_DP.pt")
            log["cold_DP"] = dict(**cold_meta, sha256=A.sha(path / "cold_DP.pt"))
            models["cold_DP"] = cold
            if any(p.requires_grad or not torch.equal(p, orig)
                   for p, orig in zip([p for m in (base, adapter) for p in m.parameters()], frozen)):
                raise ValueError("Changed frozen world model")
            meta = dict(signature=signature, training_tables=stats, arms=log, job=os.environ["SLURM_JOB_ID"])
            write_json(stamp, meta)
            del costs
        del d, y, terminal
        fitting = False
        val = A.load(root / "validation.pt", device)
        groups = json.loads((root / "groups.json").read_text())
        y, dev = targets(args, version, "validation", val, device)
        signed = json.loads((args.out.parent / W.TRANSFER / version / f"transfer_{seed}.json").read_text())
        if signed["fit"] != prior or signed["families"] != groups or signed["validation_sha256"] != dev["input_sha256"]:
            raise ValueError("Changed evaluation data")
        ref, _ = A.terminal_table(val, b, base, adapter)
        costs, stats = tables(val, y, b, base, adapter, ref.mean(-1))
        results = {name: evaluate(model, val, costs) for name, model in models.items()}
        write_json(out, dict(fit=meta, families=groups, development=dev, scores=results,
                             validation_tables=stats, evaluation_job=os.environ["SLURM_JOB_ID"]))
        print("Done", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--task", type=int, required=True, choices=range(6))
    run(parser.parse_args())
