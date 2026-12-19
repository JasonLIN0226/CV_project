"""Alternating reader versus selector updates on Motion A's sanitized data."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_motion as acq


ARMS = ("C0", "C1", "C2", "C2_reader")
ROUNDS = 3
ADAPTER_EPOCHS = 5
SELECTOR_EPOCHS = 10


def load(cls, state, device):
    model = cls()
    model.load_state_dict(state)
    return acq.freeze(model.to(device))


@torch.no_grad()
def retained(batch, actor, rule="learned"):
    _, trace = acq.online(actor, batch, rule, trace=True)
    q = batch["q"]
    cache = torch.full((len(q), batch["x"].shape[1], 2), -1, device=q.device, dtype=torch.long)
    cache[:, 5, :] = q.new_tensor([0, 1])
    for t, (pool, scores) in enumerate(trace, 6):
        drop = scores.argmax(1)
        cache[:, t, 0] = torch.where(drop == 0, pool[:, 1], pool[:, 0])
        cache[:, t, 1] = torch.where(drop == 2, pool[:, 1], pool[:, 2])
        cache[:, t] = torch.where((q >= t)[:, None], cache[:, t], cache[:, t-1])
    return cache


def fixed(q, change, length, gen):
    n = q[:, None] - 3
    idx = torch.arange(length, device=q.device).expand(len(q), -1)
    u = torch.rand(idx.shape, generator=gen, device=q.device)
    random = u.masked_fill(idx >= n, 2.).topk(2, largest=False).indices.sort(1).values
    fifo = n-1-q.new_tensor([1, 0])
    coverage = torch.cat([n*0, n-1], 1)
    policy = torch.randint(4, (len(q),), generator=gen, device=q.device)
    return torch.stack([random, fifo, coverage, change], 1)[torch.arange(len(q), device=q.device), policy]


def adapt(batch, base, adapter, actor, arm, seed):
    device = batch["q"].device
    clocks = torch.Generator(device=device).manual_seed(seed)
    draw = torch.Generator(device=device).manual_seed(seed+700)
    history = retained(batch, actor, "visual" if arm == "C1" else "learned")
    adapter.train().requires_grad_(True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=.01)
    clocks_hash = hashlib.sha256()
    updates = calls = 0
    for _ in range(ADAPTER_EPOCHS):
        for rows, q in acq.reader_order(batch, clocks):
            slots = history[rows, q]
            if arm == "C1":
                slots = fixed(q, slots, batch["x"].shape[1]-4, draw)
            ctx = acq.context(batch, rows, q)
            forecast = base(ctx) + adapter(ctx, acq.memory(batch, rows, q, slots))
            loss = (forecast - acq.targets(batch, rows, q)).square().mean()
            acq.step(loss, opt, adapter)
            updates += 1
            calls += len(rows)
            clocks_hash.update(torch.stack([rows, q]).cpu().numpy().tobytes())
    acq.freeze(adapter)
    return {"adapter_updates": updates, "adapter_calls": calls, "reader_order": clocks_hash.hexdigest()}


def fit_selector(batch, actor, costs, seed):
    q = batch["q"]
    graph = acq.graph_for(costs.shape[-1], q.device)
    scale = costs[costs > 0].mean().clamp_min(1e-6)
    rng = torch.Generator(device=q.device).manual_seed(seed)
    actor.train().requires_grad_(True)
    opt = torch.optim.AdamW(actor.parameters(), lr=2e-4, weight_decay=.01)
    updates = 0
    history = []
    for _ in range(SELECTOR_EPOCHS):
        losses = []
        for rows in torch.randperm(len(q), device=q.device, generator=rng).split(acq.BATCH):
            piece = {k: batch[k][rows] for k in ("q", "x", "act")}
            risk = acq.risk(actor(piece, graph), graph, q[rows], costs[rows])
            acq.step(risk.mean()/scale, opt, actor)
            updates += 1
            losses.append(risk.detach())
        history.append(float(torch.cat(losses).mean()))
    acq.freeze(actor)
    return {"selector_updates": updates, "fit_risk_basis": history}


def run_cell(reader, selector, base, initial, actor0, cost0, path, seed, actor_seed):
    path.mkdir(parents=True, exist_ok=True)
    report = {"seed": seed, "selector_seed": actor_seed, "base": acq.digest(base), "adapter": acq.digest(initial),
              "selector": acq.digest(actor0), "rounds": []}
    match = {}
    for arm in ARMS:
        adapter = copy.deepcopy(initial)
        actor = copy.deepcopy(actor0)
        for r in range(1, ROUNDS+1):
            start = acq.now()
            details = {"arm": arm, "round": r, "adapter_updates": 0, "selector_updates": 0,
                       "adapter_calls": 0, "cost_table_pairs": 0, "cost_table_base_predictions": 0}
            rng_seed = 720000+1000*seed+10*actor_seed+r
            if arm != "C0":
                details.update(adapt(reader, base, adapter, actor, arm, rng_seed))
                assert match.setdefault(r, details["reader_order"]) == details["reader_order"]
            details["adapter_seconds"] = acq.now()-start
            if arm != "C2_reader":
                costs = cost0
                if arm != "C0":
                    costs, calls = acq.table(selector, base, adapter)
                    details.update(cost_table_pairs=calls, cost_table_base_predictions=len(selector["q"]))
                details["cost_table_seconds"] = acq.now()-start-details["adapter_seconds"]
                details.update(fit_selector(selector, actor, costs, rng_seed+500000))
            details.update(seconds=acq.now()-start, adapter_sha256=acq.digest(adapter), actor_sha256=acq.digest(actor))
            assert arm != "C0" or details["adapter_sha256"] == report["adapter"]
            assert arm != "C2_reader" or details["actor_sha256"] == report["selector"]
            torch.save({"adapter": adapter.state_dict(), "actor": actor.state_dict()}, path / f"{arm}_{r}.pt")
            report["rounds"].append(details)
            print(f"reader {seed} selector {actor_seed} {arm} round {r} elapsed {details['seconds']:.2f}s")
    assert acq.digest(base) == report["base"]
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=list(acq.SEEDS))
    p.add_argument("--selectors", type=int, nargs="+", default=list(acq.SEEDS))
    args = p.parse_args()
    acq.sanitize()
    acq.seed_all(620)
    reader = acq.data(args.run / "reader.pt", args.device)
    selector = acq.data(args.run / "selector.pt", args.device)
    for seed in args.seeds:
        path = args.run / f"reader_{seed}"
        state = torch.load(path / "readers.pt", map_location="cpu", weights_only=True)
        base = load(acq.Recent, state["base"], args.device)
        initial = load(acq.Residual, state["shared"], args.device)
        cost0 = torch.load(path / "terminal_mse.pt", map_location=args.device, weights_only=True)
        for actor_seed in args.selectors:
            name = f"c_r{seed}_s{actor_seed}"
            actor0 = load(acq.Selector, torch.load(path / f"selector_{actor_seed}.pt", map_location="cpu",
                                                  weights_only=True), args.device)
            report = run_cell(reader, selector, base, initial, actor0, cost0, args.run / name, seed, actor_seed)
            report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            (args.out / f"{name}.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
