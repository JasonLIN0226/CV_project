"""Train v5b adapters and exact native-stride retention on frozen public LeWM outputs."""
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn

from scripts.train_scorer import acquisition_motion as dp

D, CTX = 192, 4*192+30
SEEDS = (17, 29, 43)
FIELDS = {"x", "q", "act", "pred", "target"}
ROOT = "independent_lewm_20261212"


def paths():
    return (Path(os.environ["BM_SCRATCH"])/"reproduction"/ROOT/"native_v1",
            Path(os.environ["BM_REPO"])/"runs"/ROOT)


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0]))
        if any(x in p.parts for x in ("evaluation_only", "pusht", "validation.pt", "native_validation.json")):
            raise PermissionError(p)
        if ROOT in p.parts and p.suffix in (".npz", ".npy"):
            raise PermissionError(p)


def data(folder, name, device):
    x = torch.load(folder/(name+".pt"), map_location=device, weights_only=True)
    scale = torch.load(folder/"observation_scale.pt", map_location=device, weights_only=True)
    assert set(x) == FIELDS and set(scale) == {"mean", "std"}
    valid = torch.arange(x["x"].shape[1], device=device)[None] <= x["q"][:, None]
    x["x"] = ((x["x"]-scale["mean"])/scale["std"]).masked_fill(~valid[:, :, None], 0.)
    return x


def read(batch, rows, slot):
    q = batch["q"][rows]+slot-1
    recent = dp.gather(batch["x"], rows, q[:, None]-q.new_tensor([2, 1, 0]))
    a = batch["act"][rows, slot]
    pred = batch["pred"][rows, slot]
    label = batch["target"][rows, slot]
    ctx = torch.cat([recent.flatten(1), a.flatten(1), pred], -1)
    return q, ctx, pred, label


def memory(x, rows, q, pair):
    valid = pair >= 0
    ages = (q[:, None]-pair).float()/16
    inputs = torch.cat([dp.gather(x, rows, pair.clamp_min(0)), ages[..., None]], -1)
    return inputs.masked_fill(~valid[..., None], 0.), valid


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(CTX, 128), nn.GELU())
        self.token = nn.Sequential(nn.Linear(D+1, 128), nn.GELU(), nn.Linear(128, 96), nn.GELU())
        self.out = nn.Sequential(nn.Linear(320, 256), nn.GELU(), nn.Linear(256, D))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, ctx, memory_input):
        slots, valid = memory_input
        keep = valid.unsqueeze(-1)
        vectors = self.token(slots)
        pooled = (vectors*keep).sum(1)/keep.sum(1).clamp_min(1)
        maximum = vectors.masked_fill(~keep, -torch.inf).amax(1)
        maximum = maximum.masked_fill(~keep.any(1), 0.)
        return self.out(torch.cat([self.local(ctx), pooled, maximum], dim=-1))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(D, 32), nn.GELU(), nn.Linear(32, 12))
        self.recent = nn.Sequential(nn.Linear(D, 16), nn.GELU(), nn.Linear(16, 8))
        self.head = nn.Sequential(nn.Linear(53, 64), nn.GELU(), nn.Linear(64, 3))

    def score(self, items, current, pool):
        age = (pool[..., 2:3]-pool).float()/16
        contrast = (items-current.unsqueeze(-2)).square().mean(-1)
        distance = (items-items.roll(1, -2)).square().mean(-1)
        return self.head(torch.cat([self.item(items).flatten(-2), self.recent(current),
                                    age, contrast, distance], dim=-1))

    def forward(self, x, graph):
        pool = graph["pool"]
        current = x.unfold(1, 3, 1).mean(-1)[:, pool[:, 2]+1]
        return self.score(x[:, pool], current, pool.unsqueeze(0).expand(len(x), -1, -1))


def deploy(x, q, actor):
    rows = torch.arange(len(q), device=x.device)
    pair = rows.new_tensor([0, 1])[None].expand(len(q), -1)
    for a in range(2, x.shape[1]-3):
        pool = torch.cat([pair, pair.new_full((len(q), 1), a)], 1)
        current = x[:, a+1:a+4].mean(1)
        values = dp.gather(x, rows, pool)
        if actor is None:
            drop = (values-current[:, None]).square().mean(-1).argmin(1)
        else:
            drop = actor.score(values, current, pool).argmax(1)
        nxt = torch.stack([torch.where(drop == 0, pair[:, 1], pair[:, 0]),
                           torch.where(drop == 2, pair[:, 1], pool[:, 2])], -1)
        pair = torch.where((q >= a+3)[:, None], nxt, pair)
    return pair


def fit_reader(batch, seed, epochs=60):
    start = dp.now()
    x, q = batch["x"], batch["q"]
    dp.seed_all(seed)
    shared = Adapter().to(x.device)
    empty = copy.deepcopy(shared)
    initial = dp.digest(shared)
    assert dp.digest(empty) == initial
    opts = [dp.optimizer(m) for m in (shared, empty)]
    g = torch.Generator(device=x.device).manual_seed(10000+seed)
    slots = torch.Generator(device=x.device).manual_seed(12000+seed)
    updates = 0
    for epoch in range(epochs):
        for idx in torch.randperm(2*len(x), device=x.device, generator=g).split(64):
            rows, slot = idx//2, idx%2
            t, ctx, pred, label = read(batch, rows, slot)
            pair = dp.diverse(t+1, x.shape[1]-3, slots)
            z, valid = memory(x, rows, t, pair)
            for model, opt, inputs in [(shared, opts[0], (z, valid)),
                                       (empty, opts[1], (torch.zeros_like(z), torch.zeros_like(valid)))]:
                loss = (pred+model(ctx, inputs)-label).square().mean()
                dp.step(loss, opt, model)
            updates += 1
        if (epoch+1)%10 == 0:
            print(seed, "adapter epoch", epoch+1)
    return dp.freeze(shared), dp.freeze(empty), dict(updates_each=updates, training_examples_each=epochs*2*len(q),
             parameters_each=dp.nparams(shared), init=initial, adapter=dp.digest(shared), empty=dp.digest(empty),
             seconds=dp.now()-start)


@torch.no_grad()
def table(batch, model, slot=1):
    x = batch["x"]
    rows = torch.arange(len(x), device=x.device)
    q, ctx, pred, label = read(batch, rows, slot)
    n = x.shape[1]-3
    i, j = torch.triu_indices(n, n, 1, device=x.device)
    rows, positions = torch.where(j[None] < q[:, None]-2)
    costs = x.new_zeros(len(x), n, n)
    for r, h in zip(rows.split(2048), positions.split(2048)):
        pair = torch.stack([i[h], j[h]], 1)
        y = pred[r]+model(ctx[r], memory(x, r, q[r], pair))
        costs[r, i[h], j[h]] = (y-label[r]).square().mean(-1)
    return costs, len(rows)


def fit_actor(x, q, costs, seed, epochs=50):
    start = dp.now()
    dp.seed_all(seed)
    actor = Actor().to(x.device)
    opt = dp.optimizer(actor)
    graph = dp.graph_for(costs.shape[1], x.device)
    gen = torch.Generator(device=x.device).manual_seed(seed+20200)
    scale = costs[costs > 0].mean().clamp_min(1e-6)
    updates = 0
    losses = []
    for _ in range(epochs):
        steps = []
        for idx in torch.randperm(len(x), device=x.device, generator=gen).split(64):
            logits = actor(x[idx], graph)
            risk = dp.risk(logits, graph, q[idx]+1, costs[idx])
            dp.step(risk.mean()/scale, opt, actor)
            updates += 1
            steps.append(risk.detach())
        losses.append(float(torch.cat(steps).mean()))
    return dp.freeze(actor), dict(seed=seed, updates=updates, parameters=dp.nparams(actor),
                                  seconds=dp.now()-start, stochastic_training_risk=losses, sha256=dp.digest(actor))


def main():
    sys.addaudithook(guard)
    folder, out = paths()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reader = data(folder, "reader", device)
    selector = data(folder, "selector", device)
    assert len(reader["q"]) == 2160 and len(selector["q"]) == 720
    for seed in SEEDS:
        target = folder/f"weights_{seed}.pt"
        if target.exists():
            raise FileExistsError(target)
        report = dict(reader=seed, torch=str(torch.__version__), job=os.environ["SLURM_JOB_ID"],
                      device=torch.cuda.get_device_name() if device == "cuda" else "cpu", actors={},
                      encoder_updates=0, base_calls=0, simulator_calls=0,
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        model, empty, report["adapters"] = fit_reader(reader, seed)
        start = dp.now()
        costs, count = table(selector, model)
        report.update(cost_table_seconds=dp.now()-start, cost_table_calls=count)
        actors = {}
        for s in SEEDS:
            actor, report["actors"][s] = fit_actor(selector["x"], selector["q"], costs, s)
            actors[s] = actor.state_dict()
            print("finished reader", seed, "selector", s)
        torch.save(dict(shared=model.state_dict(), empty=empty.state_dict(), actors=actors), target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
        (out/f"native_fit_{seed}.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
