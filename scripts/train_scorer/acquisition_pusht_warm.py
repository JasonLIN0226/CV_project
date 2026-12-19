"""Transfer fixed-survivor initialization to the neutral, frozen A6 selector."""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_transfer as T

F = A.F
TASKS = [(v, s) for s in A.SEEDS for v in ("v5b", "v5c")]
TRANSFER = "acquisition_transfer_20261212"
RUN = "acquisition_warm_20261212"


def restore(work, version, seed, device):
    root = work / T.SOURCE / version
    prev = work / (TRANSFER + "_retry1") / version / f"reader_{seed}"
    (base, reader), source = T.restore(root, seed, device)
    fit = json.loads((prev / "fit.json").read_text())
    checks = dict(seed=seed, version=version, source=A.sha(Path(T.__file__)), core=A.sha(Path(A.__file__)),
                  readout=A.sha(Path(T.E.__file__)), origin=source["checkpoint_sha256"],
                  train_sha256=source["inputs"], bases_sha256=source["bases"])
    for k, expected in checks.items():
        if fit[k] != expected:
            raise ValueError(f"Changed frozen transfer input {k}")
    for name in ("terminal.pt", "selector.pt"):
        if A.sha(prev / name) != fit["checkpoints"][name]:
            raise ValueError(f"Changed transfer checkpoint {name}")
    d = A.read_train(root / "train.pt", device)
    if len(d["q"]) != 2880 or fit["selector"]["seed"] != A.SEEDS[seed]:
        raise ValueError("Unexpected training split or selector")
    b = A.load(root / "bases.pt", device)
    table = A.load(prev / "terminal.pt", device)
    err = T.verify(d, b, base, reader, table, fit["costs"]["adapter_calls"])
    cold = F.R.Scorer()
    cold.load_state_dict(A.load(prev / "selector.pt", "cpu"))
    print(version, seed, "validated frozen costs", err)
    return d, table.mean(-1), b, base, reader, cold.to(device).eval().requires_grad_(False), fit


@torch.no_grad()
def rollout(d, rows, model):
    q = d["q"][rows]
    mem = torch.arange(2, device=rows.device).expand(len(q), -1)
    paths = []
    for clock in range(F.FIRST, int(q.max()) + 1):
        t = q.clamp_max(clock)
        pool = torch.cat((mem, t[:, None] - A.R), 1)
        paths.append(pool)
        drop = model(A.features(d, rows, t, pool)).argmax(-1)
        keep = torch.stack(((drop == 0).long(), 2 - (drop == 2).long()), -1)
        mem = torch.where((q >= clock)[:, None], pool.gather(1, keep), mem)
    return torch.stack(paths, 1), mem


def sample(d, model, rng):
    q = d["q"]
    if model is None:
        obs = {k: d[k].cpu().numpy() for k in ("p", "actions", "q")}
        return F.behavior_states(obs, np.arange(len(q)), rng)
    states = []
    for rows in torch.arange(len(q), device=q.device).split(128):
        paths = rollout(d, rows, model)[0].cpu().numpy()
        for row, path, stop in zip(rows.tolist(), paths, q[rows].tolist()):
            n = stop - F.FIRST + 1
            which = sorted(set(rng.choice(n, min(12, n), replace=False)) | {n - 1})
            states.extend((row, F.FIRST + i, *path[i]) for i in which)
    return np.asarray(states, dtype=np.int64)


def warm(d, costs, seed, epochs=30):
    start = A.timer(costs.device)
    rng = np.random.default_rng(seed)
    states, labels, sizes = [], [], []
    model = None
    for rnd in range(3):
        cur = torch.as_tensor(sample(d, model, rng), device=costs.device)
        r, t, i, j, a = cur.T
        if not ((r >= 0) & (r < len(costs))).all() or not (
                (i >= 0) & (i < j) & (j < a) & (a == t - A.R) & (t <= d["q"][r])).all():
            raise ValueError("Invalid training state")
        states.append(cur)
        labels.append(F.targets({clock: costs for clock in t.unique().tolist()}, cur))
        y = torch.cat(labels)
        x = torch.cat([A.features(d, s[:, 0], s[:, 1], s[:, 2:]) for s in torch.cat(states).split(4096)])
        torch.manual_seed(seed)
        model = F.R.Scorer().to(costs.device)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for ix in torch.randperm(len(y), generator=gen).to(costs.device).split(1024):
                loss = -(y[ix] * model(x[ix]).log_softmax(-1)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        del x
        model.eval()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite pretraining")
        sizes.append(len(y))
        print("warm", rnd, sizes, A.timer(costs.device) - start)
    return model.requires_grad_(False), dict(seconds=A.timer(costs.device)-start, seed=seed, pools=sizes,
        updates=sum(epochs*math.ceil(n/1024) for n in sizes), epochs_per_round=epochs, reader_calls=0)


def refine(d, costs, initial, seed):
    """A.train_selector with a supplied starting state and a fresh optimizer."""
    device = costs.device
    start = A.timer(device)
    torch.manual_seed(seed)
    model = copy.deepcopy(initial).train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(d["q"])
    stop = int(d["q"].max())
    if n % A.BATCH or device.type != "cuda":
        raise ValueError("Use complete batches and GPU allocation")
    rows = torch.arange(A.BATCH, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            A.risk(model, d, costs, rows, stop).mean().backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        loss = A.risk(model, d, costs, rows, stop).mean()
        loss.backward()
    history = []
    for epoch in range(30):
        gen = torch.Generator().manual_seed(seed + 1000 * epoch)
        total = torch.zeros((), device=device)
        for batch in torch.randperm(n, generator=gen).to(device).split(A.BATCH):
            rows.copy_(batch)
            graph.replay()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total.add_(loss.detach())
        history.append(total.item() * A.BATCH / n)
        if epoch % 5 == 0:
            print("DP", epoch+1, history[-1], A.timer(device)-start)
    if not np.isfinite(history).all():
        raise ValueError("Nonfinite selector update")
    return model.eval().requires_grad_(False), dict(seconds=A.timer(device)-start, mse=history,
        updates=30*n//A.BATCH, epochs=30, seed=seed, reader_calls=0, trainable=A.count(model),
        states_per_epoch=sum(math.comb(x-A.R+1, 3) for x in d["q"].tolist()))


def check(work):
    from scripts.train_scorer.acquisition_pusht_test import InputTests
    sys.addaudithook(T.C.guard)
    InputTests().test_dp_value_and_gradient()
    InputTests().test_no_future_inputs()
    for version, seed in TASKS:
        d, costs, _, _, _, cold, _ = restore(work, version, seed, torch.device("cpu"))
        reduced = {k: v[:4] for k, v in d.items()}
        rows = torch.arange(4)
        model, _ = warm(reduced, costs[:4], A.SEEDS[seed], epochs=1)
        for actor in (model, cold):
            torch.testing.assert_close(rollout(reduced, rows, actor)[1], A.streaming(reduced, rows, actor))
    print("All six neutral warm starts passed preflight")


@torch.no_grad()
def evaluate(val, b, base, reader, actors, groups, reference, clock):
    t = val["q"] - (20 if clock == "control" else 0)
    ref = reference[clock]
    if ref["clocks"] != t.tolist() or ref["donors"] != A.donors(groups, t).tolist():
        raise ValueError("Evaluation clocks or donor changed")
    result = dict(kept={}, mse={}, raw_mse={}, max_decode_error=0.)
    for arm, actor in actors.items():
        item = T.E.evaluate(val, b, (base, reader, None, actor), ref["kept"]["common"], groups, clock == "control")
        result["kept"][arm] = item["kept"]["own"]
        result["max_decode_error"] = max(result["max_decode_error"], item["max_decode_error"])
        for metric in ("mse", "raw_mse"):
            scores = item[metric]
            out = result[metric]
            for key, suffix in (("own", ""), ("stochastic", "_stochastic"), ("swap", "_swap")):
                out[arm + suffix] = scores[key]
            if arm == "cold":
                for key in ("masked", "reservoir", "fifo", "first", "spread", "diversity"):
                    out[key] = scores[key]
                out["A0"] = ref[metric]["A0"]
                out["A6"] = ref[metric]["A6"]
                out["archived"] = ref[metric]["own"]
    result["cold_path_changes"] = sum(a != b for a, b in zip(result["kept"]["cold"], ref["kept"]["own"]))
    return result


def run(args):
    fitting = True

    def guard(event, params):
        if fitting:
            T.C.guard(event, params)
        else:
            A.block_private(event, params)

    sys.addaudithook(guard)
    version, seed = TASKS[args.task]
    device = torch.device("cuda")
    root = args.work / T.SOURCE / version
    dest = args.work / RUN / version / f"reader_{seed}"
    out = args.out / version / f"warm_{seed}.json"
    dest.mkdir(exist_ok=True, parents=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists() or (dest / "fit.json").exists():
        raise FileExistsError("Preserve completed fit")
    d, costs, b, base, reader, cold, prior = restore(args.work, version, seed, device)
    frozen = [p.clone() for m in (base, reader) for p in m.parameters()]
    initial, pre = warm(d, costs, A.SEEDS[seed])
    F.atomic_save(initial.state_dict(), dest / "warm.pt")
    trained, post = refine(d, costs, initial, A.SEEDS[seed])
    for key in ("seed", "epochs", "trainable", "updates", "reader_calls", "states_per_epoch"):
        if post[key] != prior["selector"][key]:
            raise ValueError(f"DP schedule differs for {key}")
    if any(p.requires_grad or not torch.equal(p, old)
           for p, old in zip([p for m in (base, reader) for p in m.parameters()], frozen)):
        raise ValueError("Reader changed")
    F.atomic_save(trained.state_dict(), dest / "refined.pt")
    fit = dict(job=os.environ.get("SLURM_JOB_ID"), version=version, seed=seed, gpu=torch.cuda.get_device_name(),
               torch=str(torch.__version__), prior=prior, warm=pre, refined=post,
               code={Path(p).name: A.sha(Path(p)) for p in (__file__, F.__file__, F.R.__file__, A.__file__, T.E.__file__)},
               checkpoints={name: A.sha(dest / name) for name in ("warm.pt", "refined.pt")})
    (dest / "fit.json").write_text(json.dumps(fit, allow_nan=False, indent=2)+"\n")
    del costs, d
    fitting = False
    reference = json.loads((args.out.parent / TRANSFER / version / f"transfer_{seed}.json").read_text())
    groups = json.loads((root / "groups.json").read_text())
    digest = A.sha(root / "validation.pt")
    if reference["fit"] != prior or reference["families"] != groups or reference["validation_sha256"] != digest:
        raise ValueError("Development provenance changed")
    val = A.load(root / "validation.pt", device)
    result = dict(fit=fit, families=groups, validation_sha256=digest)
    actors = dict(cold=cold, warm=initial, refined=trained)
    for clock in T.CLOCKS:
        result[clock] = evaluate(val, b, base, reader, actors, groups, reference, clock)
        print(clock, result[clock]["cold_path_changes"], result[clock]["max_decode_error"])
    out.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False)+"\n")
    out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task", type=int, choices=range(len(TASKS)))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.work)
    else:
        run(args)
