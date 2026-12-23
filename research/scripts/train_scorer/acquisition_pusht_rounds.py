"""Matched fixed-policy and current-selector reader updates on offline PushT."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import acquisition_pusht as A

ARMS = ("C0", "C1", "C2", "adapter_only")
ROUNDS = 3
EPOCHS = 10
TORCH_PACKAGE = Path(torch.__file__).resolve().parent


def guard(event, args):
    A.block_private(event, args)
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0]))
        if "diagnostic" in str(path):
            if path.suffix not in {".py", ".pyc"} or not path.resolve().is_relative_to(TORCH_PACKAGE):
                raise PermissionError("Only training artifacts permitted")
        if "observations" in path.parts or path.name in {
                "inputs.json", "early_check.json", "groups.json", "validation.pt", "observation_index.json"}:
            raise PermissionError("Only training artifacts permitted")


@torch.no_grad()
def paired_trace(d, actor, generator, fixed=False, gap=20):
    q = d["q"]
    dev = q.device
    rows = torch.arange(len(q), device=dev)
    mem = torch.arange(2, device=dev).expand(len(q), -1)
    early = torch.zeros_like(mem)
    if int(q.min()) - gap < A.F.FIRST:
        raise ValueError("No early control")
    fifo = torch.rand(len(rows), generator=generator, device=dev) < .5
    for t in range(A.F.FIRST, int(q.max()) + 1):
        ts = q.clamp_max(t)
        pool = torch.cat((mem, ts[:, None] - A.R), 1)
        u = torch.rand(len(rows), generator=generator, device=dev)
        if fixed:
            slot = (u * (t - A.R + 1)).long().clamp_max(2)
            drop = torch.where(fifo, 0, slot)
        else:
            scores = actor(A.features(d, rows, ts, pool))
            cdf = scores.softmax(-1).cumsum(-1)
            drop = (u[:, None] >= cdf[:, :2]).long().sum(1)
        keep = torch.stack(((drop == 0).long(), 2 - (drop == 2).long()), 1)
        mem = torch.where((q >= t)[:, None], pool.gather(1, keep), mem)
        early = torch.where((q - gap == t)[:, None], mem, early)
    return torch.stack((early, mem), 1)


def update_reader(d, b, baseline, adapter, actor, fixed, seed):
    t = d["q"]
    device = t.device
    start = A.timer(device)
    rows = torch.arange(len(t), device=device)
    both = torch.stack((t - 20, t), 1)
    labels = torch.stack((d["early_y"], d["y"]), 1)
    squared = torch.stack((d["early_squared"], d["squared"]), 1)
    ctx = A.context(d, rows.repeat_interleave(2), both.flatten()).reshape(len(t), 2, -1)
    with torch.no_grad():
        base = baseline(ctx.flatten(0, 1)).reshape(len(t), 2, 2, A.RANK)
    adapter.train().requires_grad_(True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=1e-4)
    losses, matches = [], []
    generator = torch.Generator(device=device).manual_seed(seed)
    for epoch in range(EPOCHS):
        histories = paired_trace(d, actor, generator, fixed)
        if (histories[:, :, 1] > both - A.R).any() or (histories[:, :, 0] >= histories[:, :, 1]).any():
            raise ValueError("Illegal history")
        matches.append((histories[:, :, 1] == both - A.R).float().mean(0).tolist())
        total = torch.zeros(2, device=device)
        gen = torch.Generator().manual_seed(seed + 1000 * epoch)
        for ix in torch.randperm(len(t), generator=gen).to(device).split(A.BATCH):
            idx = histories[ix].flatten(0, 1)
            mask = torch.ones_like(idx, dtype=torch.bool)
            mem = A.slots(d, ix.repeat_interleave(2), both[ix].flatten(), idx, mask)
            pred = base[ix] + adapter(ctx[ix].flatten(0, 1), mem, mask).reshape(len(ix), 2, 2, A.RANK)
            loss = A.mse(pred, labels[ix], squared[ix], b).mean(-1)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
            opt.step()
            total += loss.detach().sum(0)
        losses.append((total/len(t)).tolist())
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite adapter update")
    adapter.eval().requires_grad_(False)
    return dict(seconds=A.timer(device)-start, losses=losses, latest_rate=matches,
                updates=EPOCHS*math.ceil(len(t)/A.BATCH), adapter_calls=EPOCHS*len(t)*2,
                base_calls=2*len(t), selector_decisions=0 if fixed else int((t-A.F.FIRST+1).sum())*EPOCHS)


def update_actor(d, costs, model, seed):
    device = d["p"].device
    start = A.timer(device)
    model.train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(d["q"])
    stop = int(d["q"].max())
    if n % A.BATCH or device.type != "cuda":
        raise ValueError("Use complete batches and GPU allocation")
    rows = torch.arange(A.BATCH, device=device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            A.risk(model, d, costs, rows, stop).mean().backward()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        loss = A.risk(model, d, costs, rows, stop).mean()
        loss.backward()
    history = []
    for epoch in range(EPOCHS):
        gen = torch.Generator().manual_seed(seed + 1000 * epoch)
        total = torch.zeros((), device=device)
        for batch in torch.randperm(n, generator=gen).to(device).split(A.BATCH):
            rows.copy_(batch)
            graph.replay()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total.add_(loss.detach())
        history.append(total.item() * A.BATCH / n)
    if not np.isfinite(history).all():
        raise ValueError("Nonfinite selector update")
    model.eval().requires_grad_(False)
    return dict(seconds=A.timer(device)-start, mse=history, updates=EPOCHS*n//A.BATCH,
                epochs=EPOCHS, seed=seed, reader_calls=0)


def restore(dest, device):
    ck = A.load(dest / "reader.pt", device)
    baseline, adapter, actor = A.Reader(), A.Reader(True), A.F.R.Scorer()
    baseline.load_state_dict(ck["recent"])
    adapter.load_state_dict(ck["diverse"])
    actor.load_state_dict(A.load(dest / "selector.pt", device))
    return [obj.eval().to(device).requires_grad_(False) for obj in (baseline, adapter, actor)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=["v5b", "v5c"], required=True)
    parser.add_argument("--seed", type=int, choices=A.SEEDS, required=True)
    args = parser.parse_args()
    sys.addaudithook(guard)
    device = torch.device("cuda")
    root = args.work / args.version
    dest = root / f"reader_{args.seed}"
    fit = json.loads((dest / "fit.json").read_text())
    for file, expected in fit["checkpoint_sha256"].items():
        if A.sha(dest / file) != expected:
            raise ValueError(f"Changed checkpoint {file}")
    if A.sha(root / "train.pt") != fit["inputs"] or A.sha(root / "bases.pt") != fit["bases"]:
        raise ValueError("A input changed")
    b = A.load(root / "bases.pt", device)
    d = A.read_train(root / "train.pt", device)
    early = A.load(root / "early.pt", device)
    if set(early) != {"y", "squared"}:
        raise ValueError("Unexpected early metadata")
    d.update({"early_"+k: v for k, v in early.items()})
    path = dest / "rounds"
    path.mkdir(exist_ok=True)
    initial = A.load(dest / "terminal.pt", device).mean(-1)
    signature = dict(version=args.version, seed=args.seed, selector=A.SEEDS[args.seed],
                     early=A.sha(root / "early.pt"), origin=fit["checkpoint_sha256"],
                     source=A.sha(Path(__file__)), core=A.sha(Path(A.__file__)), torch=str(torch.__version__),
                     hardware=torch.cuda.get_device_name())
    log = {}
    for arm in ARMS:
        base, adapter, actor = restore(dest, device)
        log[arm] = []
        for r in range(1, ROUNDS+1):
            target = path / f"{arm}_{r}.pt"
            if target.exists():
                saved = A.load(target, device)
                if saved["signature"] != signature:
                    raise ValueError("Mismatched resume")
                adapter.load_state_dict(saved["adapter"])
                actor.load_state_dict(saved["actor"])
                log[arm].append(saved["metrics"])
                continue
            seed = A.SEEDS[args.seed] + 41353*r
            entry = dict(arm=arm, round=r, job=os.environ.get("SLURM_JOB_ID"))
            if arm != "C0":
                entry["reader"] = update_reader(d, b, base, adapter, actor, arm == "C1", seed)
            if arm != "adapter_only":
                costs = initial
                if arm != "C0":
                    start = A.timer(device)
                    table, calls = A.terminal_table(d, b, base, adapter)
                    costs = table.mean(-1)
                    entry["table"] = dict(adapter_calls=calls, base_calls=len(d["q"]), seconds=A.timer(device)-start)
                entry["actor"] = update_actor(d, costs, actor, seed)
            log[arm].append(entry)
            A.F.atomic_save(dict(adapter=adapter.state_dict(), actor=actor.state_dict(),
                                 signature=signature, metrics=entry), target)
            print("Round complete", entry)
    outfile = args.out / args.version / f"rounds_{args.seed}.json"
    outfile.write_text(json.dumps(dict(**signature, metrics=log), indent=2) + "\n")


if __name__ == "__main__":
    main()
