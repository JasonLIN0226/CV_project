"""Post-training diagnostics for Motion A. Only this process reads privileged fields."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import acquisition_motion as acq
from scripts.prepare_data.acquisition_motion import SPLIT


def load_model(cls, state, device):
    net = cls()
    net.load_state_dict(state)
    return acq.freeze(net.to(device))


def load_fixed(run, seed, device):
    folder = run / f"reader_{seed}"
    checkpoint = torch.load(folder / "readers.pt", map_location="cpu", weights_only=True)
    base = load_model(acq.Recent, checkpoint["base"], device)
    empty = load_model(acq.Residual, checkpoint["empty"], device)
    shared = load_model(acq.Residual, checkpoint["shared"], device)
    actors = {s: load_model(acq.Selector, torch.load(folder / f"selector_{s}.pt", map_location="cpu",
                                                   weights_only=True), device) for s in acq.SEEDS}
    return base, empty, shared, actors


def eval_data(args, device):
    batch = torch.load(args.run / "dev.pt", map_location=device, weights_only=True)
    prep = torch.load(args.run / "preprocessing.pt", map_location=device, weights_only=True)
    ids = json.loads((args.run / "dev_ids.json").read_text())
    q = batch["q"].cpu().tolist()
    assert len(q) == len(ids) == 192
    _, maxlen, _ = batch["raw"].shape
    xy = np.zeros((len(ids), maxlen, 2), np.float32)
    good = np.zeros((len(ids), maxlen), bool)
    oracle, short = [], []
    for i, eid in enumerate(ids):
        with np.load(args.root / "dataset/evaluation_only" / SPLIT / f"{eid}.npz", allow_pickle=False) as src:
            xy[i, :q[i]+7] = src["states"]
            good[i, :q[i]+7] = src["sufficient"]
            oracle.append(src["evidence"])
            visible, c, end = src["visible"], int(src["t_c"]), int(src["end"])
            for t in range(5, q[i]):
                lo = t - 3 if t < c else max(t-3, c)
                if (t+6 < c or c <= t <= end-6) and visible[lo:t+1].sum() >= 2 and visible[t+3] and visible[t+6]:
                    short.append((i, t))
    batch["xy"] = torch.as_tensor(xy, device=device)
    batch["good"] = torch.as_tensor(good, device=device)
    batch["diagnostic"] = torch.tensor(np.stack(oracle), device=device)
    with np.load(args.step2 / "features/normalization.npz", allow_pickle=False) as norm, \
         np.load(args.step2 / "decoder/train_position_decoder.npz", allow_pickle=False) as dec:
        weight = dec["weight"] / (norm["std"].reshape(-1, 1) * dec["std"].reshape(-1, 1))
        bias = dec["bias"] - (norm["mean"] / norm["std"] + dec["mean"]) @ (dec["weight"] / dec["std"][:, None])
        prep["w"] = torch.tensor(weight, device=device, dtype=torch.float64)
        prep["b"] = torch.tensor(bias, device=device, dtype=torch.float64)
    return batch, prep, short


def decode(raw, prep):
    return (raw.double() @ prep["w"] + prep["b"]).float()


def reconstruction(output, prep):
    return output @ prep["basis"].T * prep["ys"] + prep["ym"]


def fill_archive(q):
    slots = torch.arange(int(q.max())-3, device=q.device).expand(len(q), -1)
    return slots.masked_fill(slots >= (q-3)[:, None], -1)


def age_swap(batch, slots):
    q, ages = batch["q"], batch["q"][:, None] - slots
    rows = torch.arange(len(q), device=q.device)
    other = rows[:, None]//2 != rows[None, :]//2
    can = other & (q[None, :] >= ages.amax(1)[:, None])
    rng = torch.Generator(device=q.device).manual_seed(605)
    choice = torch.rand((len(q), len(q)), generator=rng, device=q.device).masked_fill(~can, -1).argmax(1)
    slot = q[choice, None] - ages
    valid = can.any(1)
    assert ((slot[valid] >= 0) & (slot[valid] < q[choice][valid, None]-3)).all()
    return acq.memory(batch, choice, q[choice], slot), valid


def primary_slots(batch, actors):
    q = batch["q"]
    fifo = q[:, None] - q.new_tensor([5, 4])
    coverage = torch.stack([q*0, q-4], 1)
    result = {"A3_FIFO": fifo, "coverage": coverage,
              "visual_change": acq.online(None, batch, "visual"), "diagnostic_cue": batch["diagnostic"]}
    result.update({f"A4_{seed}": acq.online(actor, batch) for seed, actor in actors.items()})
    return result


def score_all(batch, prep, nets):
    base, empty, shared, actors = nets
    q = batch["q"]
    rows = torch.arange(len(q), device=q.device)
    slots = primary_slots(batch, actors)
    ctx, truth, xy = acq.context(batch, rows, q), acq.targets(batch, rows, q, "raw"), acq.targets(batch, rows, q, "xy")
    recent, n = base(ctx), batch["x"].shape[1]-4
    metrics = ("raw3", "raw6", "position3", "position6", "cue_pair")
    def measure(y, r, mem):
        raw = reconstruction(y, prep)
        position = decode(raw, prep)
        cue = torch.zeros(len(r), 1, device=q.device)
        if mem is not None:
            good = acq.gather(batch["good"], r, mem) & (mem >= 0)
            cue = (good.sum(1) >= 2).float()[:, None]
        return torch.cat([(raw-truth[r]).square().mean(-1), (position-xy[r]).square().mean(-1), cue], 1)

    none = acq.memory(batch, rows, q, torch.full_like(slots["A3_FIFO"], -1))
    full = fill_archive(q)
    results = {"A0": measure(recent, rows, None),
               "A_empty": measure(recent+empty(ctx, none), rows, None),
               "A1": measure(base(acq.context(batch, rows, q, slots["A3_FIFO"])), rows, slots["A3_FIFO"]),
               "masked": measure(recent+shared(ctx, none), rows, None),
               "A6_full": measure(recent+shared(ctx, acq.memory(batch, rows, q, full)), rows, full)}
    raw_pos = (decode(truth, prep)-xy).square().mean(-1)
    diagnostics = {"decoder_raw_position": raw_pos.mean(0).cpu().tolist()}
    pred, valid = {}, {}
    for name, mem in slots.items():
        pred[name] = recent+shared(ctx, acq.memory(batch, rows, q, mem))
        results[name] = measure(pred[name], rows, mem)
        if name.startswith(("A4_", "A3_")):
            swap, valid[name] = age_swap(batch, mem)
            results[name+"_swap"] = measure(recent+shared(ctx, swap), rows, None).masked_fill(
                ~valid[name][:, None], torch.nan)
    i, j = torch.triu_indices(n, n, offset=1, device=q.device)
    e, h = torch.where(j[None] < (q-3)[:, None])
    tables = torch.zeros(len(q), n, n, len(metrics), device=q.device)
    for rr, hh in zip(e.split(1024), h.split(1024)):
        mem = torch.stack([i[hh], j[hh]], 1)
        forecast = recent[rr]+shared(ctx[rr], acq.memory(batch, rr, q[rr], mem))
        tables[rr, i[hh], j[hh]] = measure(forecast, rr, mem)
    counts = ((q-3)*(q-4)//2).float()
    results["A2_random"] = tables.sum((1, 2)) / counts[:, None]
    graph = acq.graph_for(n, q.device)
    diagnostics.update(pairs_scored=len(e), mismatched_swaps={k: int((~v).sum()) for k, v in valid.items()},
                       mean_archive=float((q-3).float().mean()))
    for s, net in actors.items():
        logits = net(batch, graph)
        hard = acq.risk(logits, graph, q, tables[..., 0], hard=True)
        torch.testing.assert_close(hard, results[f"A4_{s}"][:, 0], atol=1e-5, rtol=1e-5)
        results[f"stochastic_{s}"] = torch.stack([acq.risk(logits, graph, q, tables[..., k])
                                                   for k in range(len(metrics))], 1)
    return {k: v.cpu().numpy() for k, v in results.items()}, diagnostics


def short_range(batch, prep, nets, short):
    if not short:
        return {}
    base, empty, shared, actors = nets
    rows, q = torch.tensor(short, device=batch["q"].device).T
    restricted = {k: batch[k][rows] for k in ("x", "act")}
    restricted["q"] = q
    ctx = acq.context(batch, rows, q)
    recent = base(ctx)
    truth = acq.targets(batch, rows, q, "raw")
    blank = acq.memory(batch, rows, q, torch.full_like(q[:, None].expand(-1, 2), -1))
    output = {"A0": recent, "A_empty": recent+empty(ctx, blank)}
    for seed, actor in actors.items():
        slots = acq.online(actor, restricted)
        output[f"A4_{seed}"] = recent + shared(ctx, acq.memory(batch, rows, q, slots))
    return {k: (reconstruction(v, prep)-truth).square().mean((1, 2)).cpu().numpy() for k, v in output.items()}


def timing(batch, nets, prep):
    base, empty, shared, actors = nets
    actor = actors[17]
    t = int(batch["q"].median())
    idx = int(torch.where(batch["q"] == t)[0][0])
    sample = {k: batch[k][idx:idx+1, :t+1] for k in ("x", "act")}
    sample["q"] = q = batch["q"][idx:idx+1]
    rows = q*0
    ctx = acq.context(batch, rows+idx, q)
    slots = acq.online(actor, sample)
    mem = acq.memory(sample, rows, q, slots)
    def elapsed(fn):
        for _ in range(10):
            fn()
        times = []
        for _ in range(50):
            start = acq.now()
            fn()
            times.append((acq.now()-start)*1000)
        return float(np.median(times))
    return dict(clock=t, overflows=t-5, measurements=50, batch=1,
                recent_ms=elapsed(lambda: reconstruction(base(ctx), prep)),
                adapter_ms=elapsed(lambda: reconstruction(base(ctx)+shared(ctx, mem), prep)),
                selector_episode_ms=elapsed(lambda: acq.online(actor, sample)))


def metrics(x):
    def safe(v):
        return float(np.nanmean(v)) if np.isfinite(v).any() else None
    return {k: safe(y) for k, y in {
        "raw": x[..., :2].mean(-1), "position": x[..., 2:4].mean(-1),
        "raw3": x[..., 0], "raw6": x[..., 1], "position3": x[..., 2],
        "position6": x[..., 3], "cue_pair": x[..., 4]}.items()}


def summarize(values):
    seeds = {}
    means = {}
    for name in values[0]:
        label = name
        for seed in acq.SEEDS:
            label = label.replace(f"A4_{seed}", "A4").replace(f"stochastic_{seed}", "stochastic")
        means.setdefault(label, []).extend([v[name] for v in values])
    means = {key: np.mean(items, 0) for key, items in means.items()}
    rng = np.random.default_rng(686)
    def interval(label, ref, cols):
        d = (means[label][:, cols]-means[ref][:, cols]).mean(1).reshape(-1, 2).mean(1)
        d = d[np.isfinite(d)]
        idx = rng.integers(0, len(d), (20000, len(d)))
        return {"mean": float(d.mean()), "ci": np.quantile(d[idx].mean(1), [.025, .975]).tolist(),
                "families": len(d)}
    comparisons = {}
    pairs = [(a, b) for a in ("A4", "A6_full", "A2_random", "A3_FIFO", "A_empty", "masked")
             for b in ("A0", "A_empty", "masked") if a != b]
    pairs += [("A4", key) for key in ("A2_random", "A3_FIFO", "coverage", "visual_change",
                                      "A4_swap", "diagnostic_cue", "A6_full", "stochastic")]
    pairs += [("A3_FIFO", "A3_FIFO_swap")]
    for a, b in pairs:
        comparisons[f"{a}_minus_{b}"] = {"raw": interval(a, b, slice(0, 2)),
                                          "position": interval(a, b, slice(2, 4))}
    return {name: metrics(v) for name, v in means.items()}, comparisons


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for option in ("root", "run", "out", "step2"):
        p.add_argument("--"+option, required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=list(acq.SEEDS))
    p.add_argument("--suffix", default="")
    args = p.parse_args()
    start = acq.now()
    batch, prep, short = eval_data(args, args.device)
    report = {"readers": {}, "short_queries": len(short), "short_families": len({i//2 for i, t in short}),
              "selector_seeds": list(acq.SEEDS), "scenes": "512:608", "reader_seeds": args.seeds,
              "eval_device": args.device, "dev_episodes": len(batch["q"]), "torch": str(torch.__version__)}
    values = []
    for seed in args.seeds:
        net = load_fixed(args.run, seed, args.device)
        results, diag = score_all(batch, prep, net)
        values.append(results)
        brief = short_range(batch, prep, net, short)
        print(seed, metrics(results["A0"]), metrics(results["A4_17"]), flush=True)
        np.savez_compressed(args.out / f"outcomes_{seed}{args.suffix}.npz",
                            **results, **{"short_"+k: v for k, v in brief.items()},
                            short=np.array(short))
        report["readers"][seed] = {"diagnostics": diag, "timing": timing(batch, net, prep),
                                   "short": {k: float(v.mean()) for k, v in brief.items()},
                                   "scores": {k: metrics(v) for k, v in results.items()}}
    report["means"], report["contrasts"] = summarize(values)
    report["elapsed_seconds"] = acq.now()-start
    (args.out / f"summary{args.suffix}.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("FINAL", json.dumps(report["means"], indent=2), flush=True)


if __name__ == "__main__":
    main()
