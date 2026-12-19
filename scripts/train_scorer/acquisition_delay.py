"""Exact-DP schedule transfer on the frozen two-slot A6 world model. Fit only."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from scripts.prepare_data import acquisition_delay as P

X, F, A = P.X, P.F, P.A
ARMS = ("native", "increasing", "shuffled")
PANEL = 72
JOBS = len(P.VARIANTS)*len(A.SEEDS)**2


def identity(task):
    if not 0 <= task < JOBS:
        raise ValueError(task)
    seeds = list(A.SEEDS)
    rotation, j = divmod(task // len(P.VARIANTS), len(seeds))
    return P.VARIANTS[task % len(P.VARIANTS)], seeds[j], A.SEEDS[seeds[(j+rotation) % len(seeds)]]


def paths(args):
    version, seed, actor = identity(args.task)
    folder = args.work / args.out.name / version / f"wm_{seed}" / f"actor_{actor}"
    return folder, args.out / version / f"{seed}_{actor}.json"


def parse():
    parser = argparse.ArgumentParser()
    for key in ("work", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(JOBS), required=True)
    return parser.parse_args()


def guard(event, params):
    X.T.C.guard(event, params)
    if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(params[0]))
        if p.suffix not in (".py", ".pyc") and any(
                key in p.name for key in ("validation", "delay_features", "delay_replay", "bank_long")):
            raise PermissionError("Forbidden input during schedule fitting")


def load_bank(args, version, delay, receipt, device):
    path = args.work / args.out.name / version / f"bank_{delay}.pt"
    if P.digest(path) != receipt["banks"][str(delay)]["sha256"]:
        raise ValueError("Changed projected input")
    data = A.load(path, device)
    if set(data) != {"p", "y", "squared"}:
        raise ValueError("Only observations and target projections are allowed")
    return data


@torch.no_grad()
def shifted(d, y, b, base, adapter, terminal):
    changed = {**d, "p": y["p"]}
    q = d["q"]
    rows = torch.arange(len(q), device=q.device)
    torch.testing.assert_close(y["y"][rows, q], d["y"], rtol=1e-5, atol=2e-4)
    torch.testing.assert_close(y["squared"][rows, q], d["squared"])
    ref, calls = A.terminal_table(changed, b, base, adapter)
    X.T.verify(changed, b, base, adapter, ref, calls)
    mean = ref.mean(-1)
    idx, _ = A.slot_indices(q, "fifo")
    col = F.pair_id(idx[:, 0], idx[:, 1])
    torch.testing.assert_close(terminal[rows, col], mean[rows, col], atol=6e-5, rtol=1e-5)
    costs, stats = X.tables(changed, y, b, base, adapter, mean)
    stats["reference_pairs"] = calls
    return costs, stats


def train(d, bank, seed, arm, objective, path):
    start = A.timer(d["q"].device)
    device = d["q"].device
    torch.manual_seed(seed)
    model = F.R.Scorer().to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)
    path.mkdir(exist_ok=True)
    initial = X.digest(torch.cat([v.detach().flatten() for v in model.parameters()]))
    hashes = []

    def save(epoch):
        ck = path / f"epoch_{epoch:02d}.pt"
        F.atomic_save(model.state_dict(), ck)
        hashes.append(P.digest(ck))

    save(0)
    schedule = P.schedule(arm)
    if len(schedule) != A.DP.EPOCHS or len(d["q"]) % A.BATCH:
        raise ValueError("Length or batch mismatch")
    rows = torch.arange(A.BATCH, device=device)
    delay = schedule[0]
    active = dict(q=d["q"], actions=d["actions"], p=bank[delay][0].clone())
    costs = {t: v.clone() for t, v in bank[delay][1].items()}

    def risk():
        return X.risk(model, active, costs, rows, objective == "mixed").mean()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            risk().backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        loss = risk()
        loss.backward()
    history, orders, updates = [], [], 0
    for epoch, next_delay in enumerate(schedule):
        switched = next_delay != delay
        if switched:
            delay = next_delay
            active["p"].copy_(bank[delay][0])
            for t, item in bank[delay][1].items():
                costs[t].copy_(item)
        gen = torch.Generator().manual_seed(seed + 1000 * epoch)
        order = torch.randperm(len(d["q"]), generator=gen)
        orders.append(order)
        total = torch.zeros((), device=device)
        for j, batch in enumerate(order.to(device).split(A.BATCH)):
            rows.copy_(batch)
            graph.replay()
            if j == 0 and (switched or epoch == 0):
                with torch.no_grad():
                    ref = X.risk(model, {**active, "p": bank[delay][0]}, bank[delay][1],
                                 rows, objective == "mixed").mean()
                torch.testing.assert_close(loss, ref, atol=1e-5, rtol=1e-5)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            updates += 1
            total.add_(loss.detach())
        history.append(total.item()*A.BATCH/len(d["q"]))
        save(epoch+1)
        if (epoch+1) % 6 == 0:
            print(objective, arm, epoch+1, history[-1], A.timer(device)-start)
    if updates != 1350 or not np.isfinite(history).all() or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid training")
    return dict(initial=initial, order=X.digest(torch.stack(orders)), schedule=schedule,
                objective=objective, arm=arm, updates=updates, train_mse=history, hashes=hashes,
                seconds=A.timer(device)-start, job=os.environ["SLURM_JOB_ID"])


def run(args):
    sys.addaudithook(guard)
    version, seed, actor = identity(args.task)
    path, output = paths(args)
    path.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name()
    if "H200" not in gpu:
        raise RuntimeError(gpu)
    with (path / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        if (path/"fit.json").exists():
            print("Already fitted. Proceeding to evaluation.")
            return
        d, terminal, b, base, adapter, _, prior = X.W.restore(args.work, version, seed, device)
        frozen = [p.clone() for m in (base, adapter) for p in m.parameters()]
        a = SimpleNamespace(work=args.work, out=args.out.parent / P.NEUTRAL)
        y, meta = X.targets(a, version, "train", d, device)
        receipt_path = args.out / version / "train_banks.json"
        receipt = P.read(receipt_path)
        if receipt["neutral"] != meta or receipt["script"] != P.digest(Path(P.__file__)):
            raise ValueError("Changed training source")
        signature = dict(version=version, seed=seed, actor=actor, gpu=gpu, torch=str(torch.__version__),
                         train=meta, origin=prior["origin"], banks=P.digest(receipt_path),
                         protocol=P.digest(args.out/"protocol.md"), code={p: P.digest(Path(m.__file__)) for p,m in
                         dict(train=sys.modules[__name__], pack=P, world=A, transfer=X.T, warm=X.W,
                              cross=X, dp=A.DP, features=F, scorer=F.R, weights=X.B).items()})
        start = A.timer(device)
        costs, info = X.tables(d, y, b, base, adapter, terminal)
        stats = {"0": info}
        bank = {0: (d["p"], costs)}
        print("Native", info)
        for delay in P.DELAYS:
            changed = load_bank(args, version, delay, receipt, device)
            new, stats[str(delay)] = shifted(d, changed, b, base, adapter, terminal)
            bank[delay] = (changed["p"], new)
            print("Changed", delay, stats[str(delay)])
        elapsed = A.timer(device)-start
        subset = path / "panel.pt"
        F.atomic_save(({k:d[k][:PANEL].clone() for k in ("q", "actions", "p")},
                       {t:v[:PANEL].clone() for t,v in costs.items()}), subset)
        results = {}
        for objective in X.OBJECTIVES:
            for arm in ARMS:
                key = f"{objective}_{arm}"
                dest = path / key
                record = dest / "complete.json"
                if record.exists():
                    done = P.read(record)
                    if done["signature"] != signature:
                        raise ValueError("Refusing to pool across code changes")
                    results[key] = done["metrics"]
                else:
                    results[key] = train(d, bank, actor, arm, objective, dest)
                    X.write_json(record, dict(signature=signature, metrics=results[key]))
        if len({(r["initial"], r["order"]) for r in results.values()}) != 1:
            raise ValueError("Unmatched initialization or minibatches")
        for p, ref in zip([p for m in (base, adapter) for p in m.parameters()], frozen):
            torch.testing.assert_close(p, ref, rtol=0., atol=0.)
        counts = dict(legal=sum(math.comb(t-A.R, 2)*int((d["q"]>=t).sum()) for t in costs),
                      padded=sum(math.comb(t-A.R, 2)*len(d["q"]) for t in costs))
        X.write_json(path / "fit.json", dict(signature=signature, metrics=results, tables=stats,
                                             states_per_epoch=counts, table_seconds=elapsed, panel=P.digest(subset),
                                             job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    run(parse())
