"""Train the Motion A reader and sequential selector on anonymous tensors."""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn


D = 128
BATCH = 64
BASE_EPOCHS = ADAPTER_EPOCHS = 60
SELECTOR_EPOCHS = 50
SEEDS = (17, 29, 43)


def sanitize():
    def check(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            name = str(args[0])
            if any(k in name for k in ("/evaluation_only/", "/motion_v2_fresh/", "motion-v2-2026",
                                       "decoder.npz", "/dev.pt", "/dev_ids.json")):
                raise PermissionError(name)
    sys.addaudithook(check)


def data(path, device):
    batch = torch.load(path, map_location=device, weights_only=True)
    if set(batch) != {"x", "y", "act", "q"}:
        raise ValueError("training tensors contain unapproved fields")
    return batch


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def seed_all(seed):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False


def nparams(net):
    return sum(p.numel() for p in net.parameters())


def freeze(net):
    return net.eval().requires_grad_(False)


def digest(net):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()


def gather(x, rows, t):
    return x[rows[:, None], t]


def context(batch, rows, q, replace=None):
    recent = q[:, None] + torch.arange(-3, 1, device=q.device)
    acts = q[:, None] + torch.arange(-3, 6, device=q.device)
    if replace is not None:
        recent[:, :2] = replace
        acts[:, :2] = replace
    return torch.cat([gather(batch["x"], rows, recent).flatten(1),
                      gather(batch["act"], rows, acts).flatten(1)], -1)


def targets(batch, rows, q, key="y"):
    return gather(batch[key], rows, q[:, None] + q.new_tensor([3, 6]))


def memory(batch, rows, q, slots):
    valid = slots >= 0
    idx = slots.clamp_min(0)
    age = (q[:, None] - idx).float() / 32
    values = torch.cat([gather(batch["x"], rows, idx), gather(batch["act"], rows, idx),
                        age.unsqueeze(-1)], -1)
    return values.masked_fill(~valid[:, :, None], 0.), valid


class Recent(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4*D+18, 256), nn.GELU(), nn.Linear(256, 256),
                                 nn.GELU(), nn.Linear(256, 2*D))

    def forward(self, ctx):
        return self.net(ctx).reshape(-1, 2, D)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(4*D+18, 128), nn.GELU())
        self.token = nn.Sequential(nn.Linear(D+3, 128), nn.GELU(), nn.Linear(128, 96), nn.GELU())
        self.out = nn.Sequential(nn.Linear(128+192, 256), nn.GELU(), nn.Linear(256, 2*D))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, ctx, mem):
        x, valid = mem
        feat = self.token(x)
        mask = valid[:, :, None]
        avg = (feat * mask).sum(1) / mask.sum(1).clamp_min(1)
        high = feat.masked_fill(~mask, -torch.inf).amax(1).masked_fill(~valid.any(1, keepdim=True), 0.)
        return self.out(torch.cat([self.local(ctx), avg, high], -1)).reshape(-1, 2, D)


def diverse(q, length, generator):
    idx = torch.arange(length, device=q.device).expand(len(q), -1)
    n = q[:, None] - 3
    rand = lambda size: torch.rand(size, device=q.device, generator=generator)
    slots = rand(idx.shape).masked_fill(idx >= n, 2.).topk(2, largest=False).indices.sort(1).values
    mode = rand((len(q), 1))
    slots = torch.where(mode < .25, n - 1 - q.new_tensor([1, 0]), slots)
    slots = torch.where((mode >= .25) & (mode < .4), torch.cat([n*0, n-1], -1), slots)
    slots = torch.nn.functional.pad(slots, (0, length-2), value=-1)
    slots = torch.where(mode >= .8, idx.masked_fill(idx >= n, -1), slots)
    return slots.masked_fill((rand((len(q), 1)) < .15) | (rand(idx.shape) < .05), -1)


def reader_order(batch, gen):
    q = batch["q"]
    early = 5 + ((q-5) * torch.rand(q.shape, device=q.device, generator=gen)).long()
    perm = torch.randperm(2*len(q), device=q.device, generator=gen)
    rows, clocks = perm % len(q), torch.cat([q, early])[perm]
    for row, clock in zip(rows.split(BATCH), clocks.split(BATCH)):
        yield row, clock


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.01)


def step(loss, opt, net):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()


def fit_readers(batch, seed):
    seed_all(seed)
    start, device = now(), batch["q"].device
    base = Recent().to(device)
    opt = optimizer(base)
    gen = torch.Generator(device=device).manual_seed(seed+100)
    for epoch in range(BASE_EPOCHS):
        for rows, q in reader_order(batch, gen):
            loss = (base(context(batch, rows, q)) - targets(batch, rows, q)).square().mean()
            step(loss, opt, base)
        if (epoch+1) % 20 == 0:
            print("recent", epoch+1, float(loss.detach()))
    freeze(base)
    t1 = now()
    shared = Residual().to(device)
    empty = copy.deepcopy(shared)
    assert digest(shared) == digest(empty)
    init = digest(shared)
    shared_opt, empty_opt = optimizer(shared), optimizer(empty)
    gen.manual_seed(seed+200)
    slots_gen = torch.Generator(device=device).manual_seed(seed+300)
    length = batch["x"].shape[1]-4
    for epoch in range(ADAPTER_EPOCHS):
        for rows, q in reader_order(batch, gen):
            ctx = context(batch, rows, q)
            slots = diverse(q, length, slots_gen)
            z, mask = memory(batch, rows, q, slots)
            target_delta = targets(batch, rows, q) - base(ctx)
            empty_pred = empty(ctx, (torch.zeros_like(z), torch.zeros_like(mask)))
            shared_pred = shared(ctx, (z, mask))
            a, b = (empty_pred-target_delta).square().mean(), (shared_pred-target_delta).square().mean()
            step(a, empty_opt, empty)
            step(b, shared_opt, shared)
        if (epoch+1) % 20 == 0:
            print("adapters", epoch+1, float(a.detach()), float(b.detach()))
    n = 2*len(batch["q"])
    return freeze(base), freeze(empty), freeze(shared), {
        "seed": seed, "recent_seconds": t1-start, "both_adapters_seconds": now()-t1,
        "recent_fit_examples": n*BASE_EPOCHS, "each_adapter_examples": n*ADAPTER_EPOCHS,
        "recent_updates": math.ceil(n/BATCH)*BASE_EPOCHS,
        "each_adapter_updates": math.ceil(n/BATCH)*ADAPTER_EPOCHS,
        "frozen_base_predictions_shared_during_adaptation": n*ADAPTER_EPOCHS,
        "recent_parameters": nparams(base), "adapter_parameters": nparams(shared),
        "initial_adapter_sha256": init, "shared_sha256": digest(shared), "empty_sha256": digest(empty),
        "pretraining_epochs": BASE_EPOCHS, "adapter_epochs": ADAPTER_EPOCHS,
        "slot_bytes": 4*(D+2)+8, "simulator_calls": 0
    }


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(D+2, 32), nn.GELU(), nn.Linear(32, 12))
        self.recent = nn.Sequential(nn.Linear(D, 16), nn.GELU(), nn.Linear(16, 8))
        self.head = nn.Sequential(nn.Linear(3*12+8+9, 64), nn.GELU(), nn.Linear(64, 3))

    def encode(self, batch):
        x = batch["x"]
        acts = batch["act"][:, :x.shape[1]]
        recent = x.unfold(1, 4, 1).mean(-1)
        return self.item(torch.cat([x, acts], -1)), self.recent(recent), x, recent

    def score(self, encoded, pool, a):
        emb, ctx, x, recent = encoded
        rows = torch.arange(len(x), device=x.device)[:, None]
        ages = (a[..., None] - pool).float()/32
        token = emb[rows[:, :, None], pool].flatten(2)
        align = ctx[rows, a+1]
        xx = x[rows[:, :, None], pool]
        contrast = (xx-recent[rows, a+1, None, :]).square().mean(-1)
        dist = (xx - xx.roll(1, 2)).square().mean(-1)
        return self.head(torch.cat((token, align, ages, contrast, dist), -1))

    def forward(self, batch, graph):
        pool = graph["pool"][None].expand(len(batch["q"]), -1, -1)
        return self.score(self.encode(batch), pool, pool[:, :, 2])


def graph_for(n, device):
    chunks, pool, index = [], [], []
    for a in range(2, n):
        i, j = torch.triu_indices(a, a, 1, device=device)
        index.append((i, j))
        pool.append(torch.stack([i, j, torch.full_like(i, a)], -1))
        chunks.append(len(i))
    return {"pool": torch.cat(pool), "chunks": chunks, "ij": index}


def risk(logits, graph, q, cost, hard=False):
    p = logits.softmax(-1) if not hard else nn.functional.one_hot(logits.argmax(-1), 3).to(logits)
    probabilities = p.split(graph["chunks"], 1)
    v = cost
    for a in range(len(graph["chunks"])+1, 1, -1):
        i, j = graph["ij"][a-2]
        branches = torch.stack([v[:, j, a], v[:, i, a], v[:, i, j]], -1)
        value = (probabilities[a-2]*branches).sum(-1)
        nxt = v.clone()
        nxt[:, i, j] = torch.where((q >= a+4)[:, None], value, branches[:, :, 2])
        v = nxt
    return v[:, 0, 1]


def online(actor, batch, rule="learned", trace=False):
    x, act, q = batch["x"], batch["act"], batch["q"]
    rows = torch.arange(len(q), device=q.device)
    sel = torch.stack([rows*0, rows*0+1], 1)
    history = []
    for a in range(2, x.shape[1]-4):
        pool = torch.cat([sel, torch.full_like(sel[:, :1], a)], -1)
        values = gather(x, rows, pool)
        recent = x[:, a+1:a+5].mean(1)
        if rule == "learned":
            feats = actor.item(torch.cat((values, gather(act, rows, pool)), -1))
            ctx = actor.recent(recent)
            ages = (a - pool).float()/32
            contrast = (values-recent[:, None]).square().mean(-1)
            dist = (values-values.roll(1, 1)).square().mean(-1)
            scores = actor.head(torch.cat((feats.flatten(1), ctx, ages, contrast, dist), -1))
        elif rule == "visual":
            scores = -(values-recent[:, None]).square().mean(-1)
        else:
            raise ValueError(rule)
        if trace:
            history.append((pool, scores))
        d = scores.argmax(1)
        update = torch.stack([torch.where(d == 0, pool[:, 1], pool[:, 0]),
                              torch.where(d == 2, pool[:, 1], pool[:, 2])], 1)
        sel = torch.where((q >= a+4)[:, None], update, sel)
    return (sel, history) if trace else sel


@torch.no_grad()
def table(batch, base, shared):
    q = batch["q"]
    n = batch["x"].shape[1]-4
    rows = torch.arange(len(q), device=q.device)
    ctx = context(batch, rows, q)
    delta = targets(batch, rows, q) - base(ctx)
    i, j = torch.triu_indices(n, n, offset=1, device=q.device)
    e, pair = torch.where(j[None] < (q-3)[:, None])
    loss = ctx.new_zeros(len(q), n, n)
    for r, h in zip(e.split(4096), pair.split(4096)):
        slots = torch.stack([i[h], j[h]], 1)
        pred = shared(ctx[r], memory(batch, r, q[r], slots))
        loss[r, i[h], j[h]] = (pred-delta[r]).square().mean((1, 2))
    return loss, len(e)


def fit_actor(batch, cost, seed):
    seed_all(seed)
    start = now()
    device = batch["q"].device
    net = Selector().to(device)
    opt = optimizer(net)
    n = cost.shape[-1]
    graph = graph_for(n, device)
    q = batch["q"]
    scale = cost[cost > 0].mean().clamp_min(1e-6)
    history = []
    for epoch in range(SELECTOR_EPOCHS):
        values = []
        for rows in torch.randperm(len(q), device=device).split(BATCH):
            piece = {k: batch[k][rows] for k in ("q", "x", "act")}
            value = risk(net(piece, graph), graph, q[rows], cost[rows])
            step(value.mean()/scale, opt, net)
            values.append(value.detach())
        history.append(float(torch.cat(values).mean()))
        if (epoch+1) % 10 == 0:
            print("selector", seed, epoch+1, history[-1])
    return freeze(net), {"selector_seed": seed, "selector_parameters": nparams(net),
                         "seconds": now()-start, "fit_mse_basis": history,
                         "updates": SELECTOR_EPOCHS*math.ceil(len(q)/BATCH),
                         "reachable_decisions_per_epoch": int(((q-3)*(q-4)*(q-5)//6).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    sanitize()
    reader = data(args.run / "reader.pt", args.device)
    selector = data(args.run / "selector.pt", args.device)
    for seed in args.seeds:
        print("starting reader", seed)
        base, empty, shared, report = fit_readers(reader, seed)
        folder = args.run / f"reader_{seed}"
        folder.mkdir(exist_ok=True)
        torch.save(dict(base=base.state_dict(), empty=empty.state_dict(), shared=shared.state_dict()),
                   folder / "readers.pt")
        report["hardware"] = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
        report["torch"] = str(torch.__version__)
        report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        start = now()
        cost, calls = table(selector, base, shared)
        report.update(table_seconds=now()-start, table_pairs=calls, table_base_predictions=len(selector["q"]))
        torch.save(cost.cpu(), folder / "terminal_mse.pt")
        print("finished table", report)
        report["actors"] = []
        for actor_seed in SEEDS:
            actor, metrics = fit_actor(selector, cost, actor_seed)
            torch.save(actor.state_dict(), folder / f"selector_{actor_seed}.pt")
            report["actors"].append(metrics)
        (args.out / f"reader_{seed}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
