"""Motion A5 attention and A7 joint optimization with the original split boundary."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from scripts.train_scorer import acquisition_motion as acq
from scripts.train_scorer import acquisition_motion_c as study


ARMS = ("extra_selector", "extra_adapter", "A7")
STEPS = 120


class Attention(nn.Module):
    def __init__(self, recent):
        super().__init__()
        self.frozen = acq.freeze(copy.deepcopy(recent.net[:-1]))
        self.queries = nn.Linear(256, 256)
        self.embed = nn.Sequential(nn.Linear(acq.D+3, 128), nn.GELU(), nn.Linear(128, 128))
        self.null = nn.Parameter(torch.zeros(1, 1, 128))
        self.read = nn.MultiheadAttention(128, 4, batch_first=True)
        self.out = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, acq.D))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, ctx, mem):
        x, valid = mem
        query = self.queries(self.frozen(ctx)).reshape(-1, 2, 128)
        keys = torch.cat([self.null.expand(len(ctx), -1, -1), self.embed(x)], 1)
        ignore = torch.nn.functional.pad(~valid, (1, 0), value=False)
        read, _ = self.read(query, keys, keys, need_weights=False, key_padding_mask=ignore)
        return self.out(torch.cat([query, read], 2))


def attention_fit(reader, selector, base, seed, folder):
    start = acq.now()
    device = reader["q"].device
    acq.seed_all(seed)
    shared = Attention(base).to(device)
    empty = copy.deepcopy(shared)
    init = acq.digest(shared)
    assert acq.digest(empty) == init
    gen = torch.Generator(device=device).manual_seed(seed+200)
    draw = torch.Generator(device=device).manual_seed(seed+300)
    opts = [acq.optimizer(model) for model in (shared, empty)]
    length = reader["x"].shape[1]-4
    report = {"reader_seed": seed, "initial_sha256": init, "trainable_params": sum(
        p.numel() for p in shared.parameters() if p.requires_grad), "weights_including_frozen_copy": acq.nparams(shared)}
    for _ in range(acq.ADAPTER_EPOCHS):
        for rows, q in acq.reader_order(reader, gen):
            ctx = acq.context(reader, rows, q)
            delta = acq.targets(reader, rows, q) - base(ctx)
            indices = acq.diverse(q, length, draw)
            z, mask = acq.memory(reader, rows, q, indices)
            for opt, model, inputs in [(opts[0], shared, (z, mask)),
                                       (opts[1], empty, (torch.zeros_like(z), torch.zeros_like(mask)))]:
                acq.step((model(ctx, inputs)-delta).square().mean(), opt, model)
    acq.freeze(shared)
    acq.freeze(empty)
    assert acq.digest(shared.frozen) == acq.digest(base.net[:-1]) == acq.digest(empty.frozen)
    report.update(both_adapters_seconds=acq.now()-start,
                  adapter_examples_each=2*len(reader["q"])*acq.ADAPTER_EPOCHS,
                  adapter_updates_each=2*len(reader["q"])*acq.ADAPTER_EPOCHS//acq.BATCH)
    torch.save({"shared": shared.state_dict(), "empty": empty.state_dict()}, folder / "A5.pt")
    tic = acq.now()
    cost, calls = acq.table(selector, base, shared)
    report.update(table_seconds=acq.now()-tic, table_pairs=calls, selectors={})
    for s in acq.SEEDS:
        actor, info = acq.fit_actor(selector, cost, s)
        torch.save(actor.state_dict(), folder / f"A5_{s}.pt")
        report["selectors"][s] = info
    return report


def differentiable_table(batch, base, adapter):
    q = batch["q"]
    n = batch["x"].shape[1]-4
    rows = torch.arange(len(q), device=q.device)
    ctx = acq.context(batch, rows, q)
    delta = acq.targets(batch, rows, q)-base(ctx)
    i, j = torch.triu_indices(n, n, 1, device=q.device)
    r, h = torch.where(j[None] < (q-3)[:, None])
    slots = torch.stack([i[h], j[h]], 1)
    pred = adapter(ctx[r], acq.memory(batch, r, q[r], slots))
    loss = (pred-delta[r]).square().mean((1, 2))
    return loss.new_zeros(len(q), n, n).index_put((r, i[h], j[h]), loss), len(r)


def split_loss(reader, selector, base, adapter, actor, graphs):
    with torch.no_grad():
        scost, scalls = differentiable_table(selector, base, adapter)
        probabilities = actor(reader, graphs[0])
    rcost, rcalls = differentiable_table(reader, base, adapter)
    l_actor = acq.risk(actor(selector, graphs[1]), graphs[1], selector["q"], scost)
    l_reader = acq.risk(probabilities, graphs[0], reader["q"], rcost)
    return l_actor.mean(), l_reader.mean(), scalls, rcalls


def stream(batch, seed):
    q = batch["q"]
    gen = torch.Generator(device=q.device).manual_seed(seed)
    while True:
        for rows in torch.randperm(len(q), device=q.device, generator=gen).split(acq.BATCH):
            yield {k: v[rows] for k, v in batch.items()}


def joint(reader, selector, base0, adapter0, actor0, arm, seed, s, folder):
    start = acq.now()
    base, adapter, actor = [copy.deepcopy(model).train().requires_grad_(True) for model in (base0, adapter0, actor0)]
    nets = {"base": base, "adapter": adapter, "actor": actor}
    reader_params = list(base.parameters()) + list(adapter.parameters())
    r_opt = torch.optim.AdamW(reader_params, lr=5e-5, weight_decay=.01)
    s_opt = torch.optim.AdamW(actor.parameters(), lr=2e-4, weight_decay=.01)
    graphs = [acq.graph_for(data["x"].shape[1]-4, data["q"].device) for data in (reader, selector)]
    reader_stream = stream(reader, 831000+seed*100+s)
    selector_stream = stream(selector, 841000+seed*100+s)
    calls_r = calls_s = 0
    for _ in range(STEPS):
        r_opt.zero_grad(set_to_none=True)
        s_opt.zero_grad(set_to_none=True)
        ls, lr, n_s, n_r = split_loss(next(reader_stream), next(selector_stream), base, adapter, actor, graphs)
        (ls + lr).backward()
        if arm in ("extra_selector", "extra_adapter"):
            for p in base.parameters():
                p.grad = None
        if arm == "extra_selector":
            for p in adapter.parameters():
                p.grad = None
        nn.utils.clip_grad_norm_(reader_params, 1., error_if_nonfinite=True)
        nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        r_opt.step()
        s_opt.step()
        calls_s += n_s
        calls_r += n_r
    if arm != "A7":
        assert acq.digest(base) == acq.digest(base0)
    if arm == "extra_selector":
        assert acq.digest(adapter) == acq.digest(adapter0)
    torch.save({k: v.state_dict() for k, v in nets.items()}, folder / f"{arm}_{s}.pt")
    return {"selector_seed": s, "reader_seed": seed, "seconds": acq.now()-start, "steps": STEPS,
            "reader_pair_calls": calls_r, "selector_pair_calls": calls_s,
            "base_calls": STEPS*2*acq.BATCH, "reader_epochs": STEPS*acq.BATCH/len(reader["q"]),
            "actor_epochs": STEPS*acq.BATCH/len(selector["q"]),
            "weights": {k: acq.digest(v) for k, v in nets.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    acq.sanitize()
    reader = acq.data(args.run / "reader.pt", args.device)
    selector = acq.data(args.run / "selector.pt", args.device)
    for seed in acq.SEEDS:
        folder = args.run / f"reader_{seed}"
        states = torch.load(folder / "readers.pt", map_location="cpu", weights_only=True)
        base = study.load(acq.Recent, states["base"], args.device)
        adapter = study.load(acq.Residual, states["shared"], args.device)
        report = {"attention": attention_fit(reader, selector, base, seed, folder),
                  "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                  "torch": str(torch.__version__), "joint": {}}
        print("A5 fit complete", seed)
        for s in acq.SEEDS:
            actor = study.load(acq.Selector, torch.load(folder / f"selector_{s}.pt",
                                                       map_location="cpu", weights_only=True), args.device)
            report["joint"][s] = {}
            for arm in ARMS:
                metrics = joint(reader, selector, base, adapter, actor, arm, seed, s, folder)
                report["joint"][s][arm] = metrics
                print("fit", seed, s, arm, metrics["seconds"])
        (args.out / f"extensions_{seed}.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
