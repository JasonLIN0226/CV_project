"""Independent local B6 training with the registered v5c 43/127 data and schedules."""
import argparse
import copy
import fcntl
import math
import os
from pathlib import Path
import platform
import sys
from time import monotonic
from types import SimpleNamespace

import torch

from scripts.train_scorer import acquisition_delay_local_pack as L
from scripts.train_scorer import acquisition_pusht_mps as M

X, D, P, A, F, S = L.X, L.D, L.P, L.A, L.D.F, L.S
V, SEED, ACTOR = L.VERSION, L.SEED, L.ACTOR
OUT, WORK = L.OUT, S.ROOT / "build" / L.LOCAL
CPU, DEVICE = torch.device("cpu"), torch.device("mps")
TIMES = (0, *P.DELAYS)
CACHE = Path("/private/tmp") / f"{L.LOCAL}_{os.getuid()}"
INITIAL = "9a0a7b0d8fd25738246f5cb3d58d3d6611dfa6dbba944f92ba8a1c262f1e0e6e"
ORDER = "a51f135ace12280b88bbfff631a6cf221f2af1532f491d122a7c2ad8128de80f"
KEYS = [f"{o}_{a}" for o in X.OBJECTIVES for a in D.ARMS]


def signature():
    modules = (L, M, X, D, P, A, F, X.T, X.W, X.B, A.DP, F.R)
    return dict(version=V, seed=SEED, actor=ACTOR, torch=str(torch.__version__), host=platform.machine(),
                protocol=P.digest(OUT/"protocol.md"), reference=P.digest(L.REF/"protocol.md"),
                banks=P.digest(L.REF/V/"train_banks.json"), assets=P.digest(OUT/"assets.json"),
                code={m.__name__:P.digest(Path(m.__file__)) for m in modules}, script=P.digest(Path(__file__)))


def tables():
    meta = P.read(OUT/"tables.json")
    if meta["signature"] != signature() or set(meta["banks"]) != set(map(str,TIMES)):
        raise ValueError("Changed inputs or code. Keep the existing results separate.")
    for delay in TIMES:
        info = meta["banks"][str(delay)]
        if (P.digest(CACHE/f"{delay}.pt") != info["sha256"] or info["pairs"] != 60455316
                or info["queries"] != 138393 or info["max_terminal_error"] > 6e-5):
            raise ValueError("Changed or incomplete cost table")
    return meta


def prepare():
    if (OUT/"tables.json").exists():
        tables()
        print("Reusing verified CPU tables")
        return
    start = monotonic()
    CACHE.mkdir(mode=0o700, exist_ok=True)
    if CACHE.is_symlink() or CACHE.stat().st_uid != os.getuid() or CACHE.stat().st_mode & 0o077:
        raise PermissionError(CACHE)
    assets = P.read(OUT/"assets.json")
    receipt = P.read(L.REF/V/"train_banks.json")
    args = SimpleNamespace(work=S.DATA, out=S.ROOT/"runs"/P.NEUTRAL)
    d, terminal, b, base, adapter, _, prior = X.W.restore(S.DATA, V, SEED, CPU)
    y, source = X.targets(args, V, "train", d, CPU)
    if (receipt["neutral"] != source or receipt["script"] != P.digest(Path(P.__file__))
            or assets["pack"] != P.digest(Path(L.__file__))
            or {k:r["source"] for k,r in assets["training"].items()} != receipt["banks"]):
        raise ValueError("Unverified A6 or edited projections")
    params = [p for m in (base, adapter) for p in m.parameters()]
    frozen = [p.clone() for p in params]
    banks = {}
    for delay in TIMES:
        if delay == 0:
            p = d["p"]
            costs, info = X.tables(d, y, b, base, adapter, terminal)
        else:
            changed = L.restore(L.STAGED/f"bank_{delay}.npz", dict(p=d["p"], **y), assets["training"][str(delay)])
            p = changed["p"]
            costs, info = D.shifted(d, changed, b, base, adapter, terminal)
        file = CACHE/f"{delay}.pt"
        F.atomic_save((dict(p=p, q=d["q"], actions=d["actions"]), costs), file)
        banks[str(delay)] = dict(sha256=P.digest(file), **info)
        print("Table", delay, info, monotonic()-start)
    if any(p.requires_grad or not torch.equal(p, ref) for p, ref in zip(params, frozen)):
        raise ValueError("Changed frozen world model")
    counts = dict(legal=sum(math.comb(t-A.R,2)*int((d["q"] >= t).sum()) for t in costs),
                  padded=sum(math.comb(t-A.R,2)*len(d["q"]) for t in costs))
    X.write_json(OUT/"tables.json", dict(signature=signature(), origin=prior["origin"], source=source,
                                        states_per_epoch=counts, banks=banks, seconds=monotonic()-start))
    tables()


def difference(a, b, atol=1e-5, rtol=1e-5):
    a, b = a.detach().cpu(), b.detach().cpu()
    torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
    return float((a-b).abs().max())


def optimizer(m):
    return torch.optim.AdamW(m.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)


def graph(d, costs, mixed, device):
    return M.ExactBatch({k:v.to(device) for k,v in d.items()}, {k:v.to(device) for k,v in costs.items()}, mixed)


def compare(d, costs, mixed, device):
    torch.manual_seed(ACTOR)
    ref = F.R.Scorer()
    local = copy.deepcopy(ref).to(device)
    ids = torch.arange(len(d["q"]))
    target = X.risk(ref, d, costs, ids, mixed)
    value = graph(d, costs, mixed, device).loss(local, ids.to(device))
    errors = dict(loss=difference(value, target))
    target.mean().backward()
    value.mean().backward()
    params = list(zip(ref.parameters(), local.parameters()))
    errors["gradient"] = max(difference(a.grad, b.grad, 2e-5, 1e-4) for a,b in params)
    for model in (local, ref):
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer(model).step()
    errors["update_rms"] = float(torch.cat([(a.detach()-b.detach().cpu()).flatten()
                                            for a,b in params]).square().mean().sqrt())
    if not errors["update_rms"] <= 5e-6:
        raise ValueError(errors)
    return errors


def checked():
    receipt = P.read(OUT/"parity.json")
    if (receipt["tables"] != P.digest(OUT/"tables.json") or receipt["device"] != str(DEVICE)
            or set(receipt["checks"]) != {f"{o}_{t}" for t in TIMES for o in X.OBJECTIVES}):
        raise ValueError("Missing parity checks")


def check():
    tables()
    if (OUT/"parity.json").exists():
        checked()
        print("Reusing verified parity results")
        return
    checks = {}
    rows = torch.tensor([0, 1439, 2879])
    for delay in TIMES:
        d, costs = A.load(CACHE/f"{delay}.pt", CPU)
        for objective in X.OBJECTIVES:
            key = f"{objective}_{delay}"
            checks[key] = compare({k:v[rows] for k,v in d.items()}, {k:v[rows] for k,v in costs.items()},
                                  objective == "mixed", DEVICE)
            print("Parity", key, checks[key])
    X.write_json(OUT/"parity.json", dict(tables=P.digest(OUT/"tables.json"), device=str(DEVICE),
                                       rows=rows.tolist(), checks=checks))
    checked()


def train(graphs, arm, objective, path):
    start = M.timestamp(DEVICE)
    path.mkdir(exist_ok=True)
    torch.manual_seed(ACTOR)
    model = F.R.Scorer().to(DEVICE).train()
    initial = X.digest(torch.cat([v.detach().flatten() for v in model.parameters()]))
    schedule = P.schedule(arm)
    orders = torch.stack([torch.randperm(2880, generator=torch.Generator().manual_seed(ACTOR+1000*e))
                          for e in range(A.DP.EPOCHS)])
    if initial != INITIAL or X.digest(orders) != ORDER or len(schedule) != len(orders):
        raise ValueError("Unmatched initialization or minibatch order")
    opt = optimizer(model)
    history, hashes, updates = [], [], 0
    for epoch in range(len(schedule)+1):
        if epoch:
            total = torch.zeros((), device=DEVICE)
            dp = graphs[schedule[epoch-1]]
            for rows in orders[epoch-1].to(DEVICE).split(A.BATCH):
                opt.zero_grad(set_to_none=True)
                loss = dp.loss(model, rows).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                total.add_(loss.detach())
                updates += 1
            history.append(total.item()*A.BATCH/2880)
            if not math.isfinite(history[-1]):
                raise ValueError("Invalid loss")
            print(objective, arm, epoch, history[-1], M.timestamp(DEVICE)-start)
        checkpoint = path/f"epoch_{epoch:02d}.pt"
        F.atomic_save({k:v.cpu() for k,v in model.state_dict().items()}, checkpoint)
        hashes.append(P.digest(checkpoint))
    if updates != 1350 or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid selector updates")
    return dict(initial=initial, order=ORDER, schedule=schedule, objective=objective, arm=arm, updates=updates,
                train_mse=history, hashes=hashes, seconds=M.timestamp(DEVICE)-start)


def verify_arm(path, sign):
    receipt = P.read(path/"complete.json")
    r = receipt["metrics"]
    if (receipt["signature"] != sign or f"{r['objective']}_{r['arm']}" != path.name
            or r["schedule"] != P.schedule(r["arm"]) or r["initial"] != INITIAL or r["order"] != ORDER
            or r["updates"] != 1350 or len(r["hashes"]) != 31
            or any(P.digest(path/f"epoch_{i:02d}.pt") != h for i,h in enumerate(r["hashes"]))):
        raise ValueError(f"Invalid checkpoint series in {path}")
    return r


def fit():
    meta = tables()
    checked()
    sign = dict(**meta["signature"], origin=meta["origin"], parity=P.digest(OUT/"parity.json"), gpu=str(DEVICE))
    metrics = {}
    for objective in X.OBJECTIVES:
        graphs = {}
        for arm in D.ARMS:
            key = f"{objective}_{arm}"
            path = WORK/key
            if not (path/"complete.json").exists():
                for delay in sorted(set(P.schedule(arm))-set(graphs)):
                    graphs[delay] = graph(*A.load(CACHE/f"{delay}.pt", CPU), objective == "mixed", DEVICE)
                result = train(graphs, arm, objective, path)
                X.write_json(path/"complete.json", dict(signature=sign, metrics=result))
            metrics[key] = verify_arm(path, sign)
            print("Verified", key)
        del graphs
        torch.mps.empty_cache()
    receipt = dict(signature=sign, metrics=metrics, tables=meta["banks"], states_per_epoch=meta["states_per_epoch"])
    if (OUT/"fit.json").exists():
        if P.read(OUT/"fit.json") != receipt:
            raise ValueError("Existing fit differs")
    else:
        X.write_json(OUT/"fit.json", receipt)
    print("All six fits verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "check", "fit"))
    stage = parser.parse_args().stage
    sys.addaudithook(D.guard)
    WORK.mkdir(exist_ok=True, parents=True)
    if stage != "prepare" and (not torch.backends.mps.is_available()
                               or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"):
        raise RuntimeError("Apple GPU with CPU fallback disabled required")
    with (WORK/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage == "prepare":
            prepare()
        else:
            with (WORK.parent/"pusht_mac_gpu.lock").open("a") as gpu:
                print("Waiting for the shared PushT GPU lock")
                fcntl.flock(gpu, fcntl.LOCK_EX)
                {"check":check, "fit":fit}[stage]()
