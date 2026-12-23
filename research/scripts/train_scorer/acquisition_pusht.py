"""Train and evaluate PushT memory acquisition without privileged inputs."""
import argparse
import copy
import json
import math
import os
import platform
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from scripts.prepare_data.acquisition_pusht import HORIZONS, RANK, block_private, sha
from scripts.train_scorer import pusht_exact_dp as DP
from scripts.train_scorer import pusht_feedback as F

R = 4
WIDTH = 256
BATCH = 64
EPOCHS = 60
SEEDS = {17: 113, 29: 127, 43: 149}
TRAIN_KEYS = {"q", "p", "actions", "y", "squared"}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timer(device):
    sync(device)
    return monotonic()


def count(model):
    return sum(p.numel() for p in model.parameters())


def load(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def read_train(path, device):
    d = load(path, device)
    if set(d) != TRAIN_KEYS:
        raise ValueError("Training inputs are not sanitized")
    return d


def select(x, rows, t):
    return x[rows[:, None], t]


def actions(d, rows, t):
    a = select(d["actions"], rows, (t - 1).clamp_min(0))
    return torch.where((t > 0).unsqueeze(-1), a, 0.)


def context(d, rows, t, replace=False):
    recent = t[:, None] + torch.arange(1-R, 1, device=t.device)
    if replace:
        recent[:, :2] -= 2
    planned = t[:, None] + torch.arange(max(HORIZONS), device=t.device)
    p = torch.cat((select(d["p"], rows, recent), actions(d, rows, recent)), -1)
    return torch.cat((p.flatten(1), select(d["actions"], rows, planned).flatten(1)), -1)


def slots(d, rows, t, idx, mask):
    x = torch.cat((select(d["p"], rows, idx), actions(d, rows, idx),
                   (t[:, None] - idx)[..., None] / 64.), -1)
    return x.masked_fill(~mask[..., None], 0.)


def slot_indices(t, mode):
    n = t - R + 1
    fifo = n[:, None] - torch.tensor([2, 1], device=t.device)
    if mode == "full":
        idx = torch.arange(int(n.max()), device=t.device).expand(len(t), -1)
        mask = idx < n[:, None]
        return idx.masked_fill(~mask, 0), mask
    if mode == "empty":
        return torch.zeros_like(fifo), torch.zeros_like(fifo, dtype=torch.bool)
    if mode == "fifo":
        return fifo, torch.ones_like(fifo, dtype=torch.bool)
    if mode != "diverse":
        raise ValueError(mode)
    first = (torch.rand(len(t), device=t.device) * n).long().minimum(n-1)
    other = (torch.rand(len(t), device=t.device) * (n-1)).long().minimum(n-2)
    other += (other >= first).long()
    pair = torch.stack((first, other), 1).sort(1).values
    p = torch.rand(len(t), device=t.device)
    idx = torch.where((p < .50)[:, None], pair, fifo)
    idx[:, 0] = torch.where((p >= .50) & (p < .65), first, idx[:, 0])
    mask = torch.stack((p < .85, (p < .50) | ((p >= .65) & (p < .85))), 1)
    return idx, mask


class Reader(nn.Module):
    def __init__(self, adapter=False):
        super().__init__()
        self.adapter = adapter
        self.view = nn.Sequential(nn.Linear(R * (RANK+2) + 2 * max(HORIZONS), WIDTH), nn.GELU())
        if adapter:
            self.memory = nn.Sequential(nn.Linear(RANK+3, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU())
        self.head = nn.Sequential(nn.Linear((3 if adapter else 1) * WIDTH, WIDTH), nn.GELU(),
                                  nn.Linear(WIDTH, WIDTH), nn.GELU(),
                                  nn.Linear(WIDTH, len(HORIZONS) * RANK))
        if adapter:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, ctx, mem=None, mask=None):
        x = self.view(ctx)
        if self.adapter:
            h = self.memory(mem).masked_fill(~mask[..., None], 0.)
            mean = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            mx = h.masked_fill(~mask[..., None], -1e9).amax(1)
            mx = mx.masked_fill(~mask.any(1, keepdim=True), 0.)
            x = torch.cat((x, mean, mx), -1)
        return self.head(x).reshape(-1, len(HORIZONS), RANK)


def mse(coeff, y, squared, b):
    return ((coeff @ b["gram"] * coeff).sum(-1) - 2*(coeff*y).sum(-1)
            + squared) / b["mean"].numel()


def fit_reader(d, b, model, seed, mode, recent=None):
    device = d["p"].device
    start = timer(device)
    rows = torch.arange(len(d["q"]), device=device)
    ctx = context(d, rows, d["q"])
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    torch.manual_seed(seed + 500)
    initial = None
    fixed = None
    if recent is not None:
        fixed = recent(ctx).detach()
        if mode == "full":
            fixed_history = slot_indices(d["q"], "full")
    history = []
    for epoch in range(EPOCHS):
        generator = torch.Generator().manual_seed(seed + 103 * epoch)
        totals = torch.zeros((), device=device)
        for minibatch in torch.randperm(len(rows), generator=generator).to(device).split(BATCH):
            t = d["q"][minibatch]
            if recent is None:
                pred = model(ctx[minibatch])
            else:
                if mode == "full":
                    idx, mask = [x[minibatch] for x in fixed_history]
                else:
                    idx, mask = slot_indices(t, mode)
                mem = slots(d, minibatch, t, idx, mask)
                if mode == "empty" and initial is None and (mem.any() or mask.any()):
                    raise ValueError("Nonzero empty memory")
                delta = model(ctx[minibatch], mem, mask)
                if initial is None:
                    initial = delta.abs().max().item()
                    if initial != 0.:
                        raise ValueError("Nonzero correction at initialization")
                pred = fixed[minibatch] + delta
            loss = mse(pred, d["y"][minibatch], d["squared"][minibatch], b).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            totals += loss.detach() * len(minibatch)
        history.append(totals.item() / len(rows))
        decay.step()
    model.eval().requires_grad_(False)
    if not np.isfinite(history).all():
        raise ValueError("Fit diverged")
    result = dict(seconds=timer(device) - start, mse=history, initial_max_correction=initial,
                  trainable=count(model), updates=EPOCHS*math.ceil(len(rows)/BATCH),
                  predictions=EPOCHS*len(rows), frozen_base_predictions=0 if recent is None else len(rows))
    print(mode, result["seconds"], history[-1])
    return result


def features(d, rows, t, idx):
    recent = t[:, None] + torch.arange(1 - R, 1, device=t.device)
    z = d["p"][rows, t]
    p = select(d["p"], rows, idx)
    repeat = lambda x: x[:, None].expand(-1, idx.shape[1], -1)
    age = torch.log1p(t[:, None] - idx) / math.log(65)
    return torch.cat((p, p - repeat(z), repeat(z), repeat(select(d["p"], rows, recent).mean(1)),
                      age[:, :, None], actions(d, rows, idx), repeat(d["actions"][rows, t-1])), -1)


@torch.no_grad()
def terminal_table(d, b, recent, adapter):
    t = d["q"]
    m = int(t.max()) - R + 1
    dev = t.device
    table = torch.zeros(len(t), math.comb(m, 2), 2, device=dev)
    total_calls = 0
    for q in t.unique().tolist():
        n = q - R + 1
        i, j = F.pairs(n, dev)
        for rows in torch.where(t == q)[0].split(24):
            times = t[rows]
            idx = torch.arange(n, device=dev).expand(len(rows), -1)
            mem = slots(d, rows, times, idx, torch.ones_like(idx, dtype=torch.bool))
            ctx = context(d, rows, times)
            base = recent(ctx)
            h, x = adapter.memory(mem), adapter.view(ctx)
            left, right = h[:, i], h[:, j]
            joint = torch.cat((x[:, None].expand(-1, len(i), -1),
                               .5*(left + right), torch.maximum(left, right)), -1)
            delta = adapter.head(joint).reshape(len(rows), len(i), 2, RANK)
            table[rows, :len(i)] = mse(base[:, None] + delta, d["y"][rows, None], d["squared"][rows, None], b)
            total_calls += len(rows) * len(i)
    if not torch.isfinite(table).all():
        raise ValueError("Nonfinite pair cost")
    return table, total_calls


def risk(model, d, table, rows, stop):
    q = d["q"][rows]
    v = table[rows]
    for t in range(stop, F.FIRST - 1, -1):
        i, j, idx, branch = DP.geometry(t, rows.device)
        clocks = q.clamp_max(t)
        eligible = idx[None, :].minimum(clocks[:, None] - R)
        inp = features(d, rows, clocks, eligible)
        p = F.all_logits(model, inp, i, j).softmax(-1)
        nxt = (p * v[:, branch]).sum(-1)
        v = torch.where((q >= t)[:, None], nxt, v[:, :len(i)])
    return v[:, 0]


def train_selector(d, costs, seed):
    torch.manual_seed(seed)
    device = d["p"].device
    start = timer(device)
    model = F.R.Scorer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(d["q"])
    stop = int(d["q"].max())
    rows = torch.arange(BATCH, device=device)
    if n % BATCH or device.type != "cuda":
        raise ValueError("Use a complete batch and GPU allocation")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            risk(model, d, costs, rows, stop).mean().backward()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        loss = risk(model, d, costs, rows, stop).mean()
        loss.backward()
    history = []
    for epoch in range(30):
        generator = torch.Generator().manual_seed(seed + 1000 * epoch)
        total = torch.zeros((), device=device)
        for batch in torch.randperm(n, generator=generator).to(device).split(BATCH):
            rows.copy_(batch)
            graph.replay()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total.add_(loss.detach())
        history.append(total.item() * BATCH / n)
        if epoch % 5 == 0:
            print("selector", epoch+1, history[-1], timer(device) - start)
    if not np.isfinite(history).all():
        raise ValueError("Nonfinite expected risk")
    info = dict(seconds=timer(device)-start, updates=30*n//BATCH, mse=history,
                seed=seed, trainable=count(model), reader_calls=0, epochs=30,
                states_per_epoch=sum(math.comb(x - R + 1, 3) for x in d["q"].tolist()))
    return model.eval().requires_grad_(False), info


@torch.no_grad()
def streaming(d, rows, model=None):
    mem = torch.arange(2, device=rows.device)[None, :].expand(len(rows), -1)
    q = d["q"][rows]
    for t in range(F.FIRST, int(q.max()) + 1):
        ts = q.clamp_max(t)
        pool = torch.cat((mem, (ts[:, None] - R)), 1)
        if model is None:
            p = select(d["p"], rows, pool)
            logits = (p.roll(1, dims=1) - p.roll(-1, dims=1)).square().sum(-1)
        else:
            logits = model(features(d, rows, ts, pool))
        drop = logits.argmax(-1)
        chosen = torch.stack(((drop == 0).long(), 2 - (drop == 2).long()), -1)
        mem = torch.where((q >= t)[:, None], pool.gather(1, chosen), mem)
    return mem


def donors(groups, t):
    rng = np.random.default_rng(4113)
    fam, times = np.asarray(groups), t.cpu().numpy()
    result = []
    for i, gid in enumerate(fam):
        options = np.flatnonzero((times == times[i]) & (fam != gid))
        if not len(options):
            options = np.flatnonzero((times >= times[i]) & (fam != gid))
        if not len(options):
            raise ValueError("No eligible timestamp-matched swap donor")
        result.append(rng.choice(options))
    return torch.as_tensor(result, device=t.device)


def elapsed(fn, device):
    for _ in range(2):
        fn()
    times = []
    for _ in range(7):
        start = timer(device)
        fn()
        times.append((timer(device) - start)*1000)
    return float(np.median(times))


@torch.no_grad()
def evaluate(d, b, recent, empty, shared, full, scorer, groups, control=False):
    suffix = "_control" if control else ""
    d = {**d, "q": d["q"] - 20 if control else d["q"], "target": d["target" + suffix],
         "y": d["y" + suffix], "squared": d["squared" + suffix]}
    t = d["q"]
    dev = t.device
    rows = torch.arange(len(t), device=dev)
    donor = donors(groups, t)
    idx_empty, mask_empty = slot_indices(t, "empty")
    idx_fifo, mask_fifo = slot_indices(t, "fifo")
    idx_full, mask_full = slot_indices(t, "full")
    idx_learn = streaming(d, rows, scorer)
    idx_dist = streaming(d, rows)
    early = torch.arange(2, device=dev)[None, :].expand(len(t), -1)
    spread = torch.stack((early[:, 0], idx_fifo[:, 1]), 1)
    ctx = context(d, rows, t)
    base = recent(ctx)
    scores, raw, kept = {}, {}, {}

    def record(name, coeff):
        diff = coeff @ b["basis"].T + b["offset"] - d["target"]
        scores[name] = diff.square().mean(-1)
        raw[name] = (diff * b["std"]).square().mean(-1)

    def corrected(adapter, idx, mask, src=rows):
        return base + adapter(ctx, slots(d, src, t, idx, mask), mask)

    record("A0", base)
    record("A1", recent(context(d, rows, t, replace=True)))
    record("A-empty", corrected(empty, idx_empty, mask_empty))
    record("masked", corrected(shared, idx_empty, mask_empty))
    record("A6", corrected(full, idx_full, mask_full))
    record("A6_swap", corrected(full, idx_full, mask_full, donor))
    record("A6_masked", corrected(full, idx_empty, mask_empty))
    for name, idx in [("A3", idx_fifo), ("A4", idx_learn), ("first", early),
                      ("spread", spread), ("diversity", idx_dist)]:
        if not ((idx[:, 0] < idx[:, 1]) & (idx[:, 1] <= t - R)).all():
            raise ValueError("Invalid history slots")
        record(name, corrected(shared, idx, mask_fifo))
        record(name + "_swap", corrected(shared, idx, mask_fifo, donor))
        kept[name] = idx.cpu().tolist()

    n_pairs = (t - R + 1)*(t - R)//2
    table_error = 0.
    for tag, src in [("", rows), ("_swap", donor)]:
        table, raw_table = [], []
        for row in rows:
            n = int(n_pairs[row])
            i, j = F.pairs(int(t[row]) - R + 1, dev)
            idx = torch.stack((i, j), -1)
            selected = torch.full((n,), True, device=dev)[:, None].expand(-1, 2)
            mem = slots(d, src[row].expand(n), t[row].expand(n), idx, selected)
            coeff = base[row] + shared(ctx[row].expand(n, -1), mem, selected)
            diff = coeff @ b["basis"].T + b["offset"] - d["target"][row]
            table.append(diff.square().mean(-1))
            raw_table.append((diff * b["std"]).square().mean(-1))
        scores["A2" + tag] = torch.stack([x.mean(0) for x in table])
        raw["A2" + tag] = torch.stack([x.mean(0) for x in raw_table])
        if not tag:
            compact, calls = terminal_table(d, b, recent, shared)
            table = nn.utils.rnn.pad_sequence(table, batch_first=True)
            raw_table = nn.utils.rnn.pad_sequence(raw_table, batch_first=True)
            table_error = (compact - table).abs().max().item()
            if table_error > 5e-5 or not torch.isfinite(table).all():
                raise ValueError(f"Explicit reconstruction mismatch {table_error}")
            for h in range(2):
                for data, values in [(scores, table), (raw, raw_table)]:
                    data.setdefault("A4_stochastic", torch.zeros(len(t), 2, device=dev))[:, h] = risk(
                        scorer, d, values[:, :, h], rows, int(t.max()))

    latency = {
        "A0": elapsed(lambda: recent(ctx), dev),
        "A-empty": elapsed(lambda: recent(ctx) + empty(ctx, slots(d, rows, t, idx_empty, mask_empty), mask_empty), dev),
        "A3": elapsed(lambda: recent(ctx) + shared(ctx, slots(d, rows, t, idx_fifo, mask_fifo), mask_fifo), dev),
        "A6": elapsed(lambda: recent(ctx) + full(ctx, slots(d, rows, t, idx_full, mask_full), mask_full), dev),
        "A4_select": elapsed(lambda: streaming(d, rows, scorer), dev),
        "diversity_select": elapsed(lambda: streaming(d, rows), dev),
    }
    return dict(mse={k: v.cpu().tolist() for k, v in scores.items()},
                raw_mse={k: v.cpu().tolist() for k, v in raw.items()},
                clocks=t.cpu().tolist(), donors=donor.cpu().tolist(), kept=kept,
                table_error=table_error, unique_pairs=calls, batch_latency_ms=latency)


def train(d, b, seed, dest):
    device = d["p"].device
    torch.manual_seed(seed)
    recent = Reader().to(device)
    info = {"A0": fit_reader(d, b, recent, seed, "recent")}
    torch.manual_seed(seed + 200)
    init = Reader(adapter=True).to(device)
    adapters = []
    for mode in ("empty", "diverse", "full"):
        model = copy.deepcopy(init)
        info[mode] = fit_reader(d, b, model, seed, mode, recent)
        adapters.append(model)
    ck = {key: m.state_dict() for key, m in zip(("recent", "empty", "diverse", "full"), [recent] + adapters)}
    F.atomic_save(ck, dest / "reader.pt")
    start = timer(device)
    table, calls = terminal_table(d, b, recent, adapters[1])
    info["costs"] = dict(seconds=timer(device) - start, adapter_calls=calls, base_calls=len(d["q"]))
    print("Cost table", info["costs"])
    F.atomic_save(table, dest / "terminal.pt")
    actor, info["A4"] = train_selector(d, table.mean(-1), SEEDS[seed])
    F.atomic_save(actor.state_dict(), dest / "selector.pt")
    return [recent] + adapters + [actor], info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=["v5b", "v5c"], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    fitting = True

    def guard(event, inputs):
        block_private(event, inputs)
        if fitting and event == "open" and isinstance(inputs[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(inputs[0]))
            if path.name in ("inputs.json", "groups.json", "validation.pt", "observation_index.json") or "observations" in path.parts:
                raise PermissionError("No episode metadata or development inputs during fitting")
    sys.addaudithook(guard)
    device = torch.device("cuda")
    seed = args.seed
    root = args.work / args.version
    dest = root / f"reader_{seed}"
    dest.mkdir(exist_ok=True)
    out = args.out / args.version / f"reader_{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    print("Device", torch.cuda.get_device_name(), args.version, seed)
    train_hash = sha(root / "train.pt")
    basis_hash = sha(root / "bases.pt")
    b = load(root / "bases.pt", device)
    if args.score_only:
        info = json.loads((dest / "fit.json").read_text())
        models = [Reader()] + [Reader(True) for _ in range(3)] + [F.R.Scorer()]
        ck = load(dest / "reader.pt", device)
        ck["selector"] = load(dest / "selector.pt", device)
        for m, key in zip(models, ("recent", "empty", "diverse", "full", "selector")):
            m.load_state_dict(ck[key])
            m.eval().to(device)
    else:
        if (dest / "fit.json").exists():
            raise FileExistsError("Use --score-only for a completed fit")
        models, info = train(read_train(root / "train.pt", device), b, seed, dest)
        info.update(fit_job=os.environ.get("SLURM_JOB_ID"), seed=seed, version=args.version,
                    inputs=train_hash, bases=basis_hash, gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), host=platform.node(), source_sha256=sha(Path(__file__)),
                    checkpoint_sha256={p: sha(dest / p) for p in ("reader.pt", "selector.pt", "terminal.pt")})
        (dest / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
    fitting = False
    provenance = json.loads((out.parent / "inputs.json").read_text())
    if info["bases"] != provenance["basis_sha256"] or info["inputs"] != provenance["train"]["sha256"]:
        raise ValueError("Training input mismatch")
    if sha(root / "validation.pt") != provenance["validation"]["sha256"]:
        raise ValueError("Development input mismatch")
    val = load(root / "validation.pt", device)
    groups = json.loads((root / "groups.json").read_text())
    result = dict(train=info, families=groups, eval_job=os.environ.get("SLURM_JOB_ID"),
                  eval_source_sha256=sha(Path(__file__)), bytes_per_slot=(RANK+2)*4 + 8)
    for control in (False, True):
        key = "control" if control else "terminal"
        result[key] = evaluate(val, b, *models, groups, control)
        print("Reconstruction agreement", key, result[key]["table_error"])
    out.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False) + "\n")
    out.with_suffix(".tmp").replace(out)
    print("Complete", out)


if __name__ == "__main__":
    main()
