"""Evaluate A5/A7 at common and native decisions with frozen development splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import acquisition_motion as ev
from scripts.evaluate import acquisition_motion_c as evc
from scripts.train_scorer import acquisition_motion as acq
from scripts.train_scorer import acquisition_motion_extensions as ext


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def evaluate(batch, labels, base, adapter, actor, ref, empty=None):
    rows = torch.arange(len(batch["q"]))
    q = batch["q"]
    ctx = acq.context(batch, rows, q)
    pred = base(ctx)
    slots = acq.online(actor, batch)
    def value(memory, net=adapter):
        return evc.evaluate(pred+net(ctx, memory), labels, rows, q).cpu().numpy()
    def read(slots):
        return value(acq.memory(batch, rows, q, slots))
    blank = acq.memory(batch, rows, q, torch.full_like(slots, -1))
    swap, valid = ev.age_swap(batch, slots)
    changed = value(swap)
    changed[~valid.cpu().numpy()] = np.nan
    values = {"fixed": read(ref), "native": read(slots), "masked": value(blank),
              "fifo": read(q[:, None]-q.new_tensor([5, 4])),
              "full": read(ev.fill_archive(q)), "informative": read(batch["diagnostic"]),
              "swap": changed}
    if empty is not None:
        values["empty"] = value(blank, empty)
    cue_pair = acq.gather(batch["good"], rows, slots).all(1)
    n = batch["x"].shape[1]-4
    i, j = torch.triu_indices(n, n, 1)
    r, h = torch.where(j[None] < (q-3)[:, None])
    table = torch.zeros((len(q), n, n, 2), dtype=torch.float64)
    for rr, hh in zip(r.split(2048), h.split(2048)):
        pair = torch.stack([i[hh], j[hh]], 1)
        output = pred[rr] + adapter(ctx[rr], acq.memory(batch, rr, q[rr], pair))
        table[rr, i[hh], j[hh]] = evc.evaluate(output, labels, rr, q[rr])
    values["random"] = (table.sum((1, 2)) / ((q-3)*(q-4)/2)[:, None]).numpy()
    graph = acq.graph_for(n, "cpu")
    logits = actor(batch, graph)
    values["stochastic"] = torch.stack([acq.risk(logits, graph, q, table[..., k]) for k in range(2)], 1).numpy()
    hard = acq.risk(logits, graph, q, table[..., 0], hard=True)
    torch.testing.assert_close(hard, torch.from_numpy(values["native"][:, 0]), rtol=1e-5, atol=1e-6)
    return values, cue_pair.float().numpy(), len(r)+len(rows)*(7+int(empty is not None))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for opt in ("out", "run", "root", "step2"):
        p.add_argument("--"+opt, type=Path, required=True)
    args = p.parse_args()
    start = acq.now()
    batch, prep, _ = ev.eval_data(args, "cpu")
    labels = evc.score_targets(batch, prep)
    all_arms = ["A4", "A5", *ext.ARMS]
    results = {name: [] for name in all_arms}
    cues = {name: [] for name in all_arms}
    seedwise = {}
    calls = 0
    timing = {}
    for seed in acq.SEEDS:
        folder = args.run / f"reader_{seed}"
        base, empty, residual, actors = ev.load_fixed(args.run, seed, "cpu")
        xstate = weights(folder / "A5.pt")
        attention, attn_empty = [ev.load_model(lambda: ext.Attention(base), xstate[k], "cpu") for k in ("shared", "empty")]
        for s, actor in actors.items():
            key = f"r{seed}_s{s}"
            seedwise[key] = {}
            attn_actor = ev.load_model(acq.Selector, weights(folder/f"A5_{s}.pt"), "cpu")
            systems = {"A4": (base, residual, actor, empty), "A5": (base, attention, attn_actor, attn_empty)}
            for name in ext.ARMS:
                checkpoint = weights(folder/f"{name}_{s}.pt")
                systems[name] = tuple(ev.load_model(cls, checkpoint[k], "cpu") for cls, k in [
                    (acq.Recent, "base"), (acq.Residual, "adapter"), (acq.Selector, "actor")]) + (None,)
            fixed = acq.online(actor, batch)
            for name, (recent, adapter, writer, blank) in systems.items():
                values, cue, n = evaluate(batch, labels, recent, adapter, writer, fixed, blank)
                calls += n
                results[name].append(values)
                cues[name].append(cue)
                seedwise[key][name] = {**evc.means(values), "cue_pair": float(cue.mean())}
                if s == 17 and name in ("A5", "A7"):
                    timing[f"{name}_{seed}"] = ev.timing(batch, (recent, blank, adapter, {17: writer}), prep)
            print("scored", key)
    pooled = {name: {k: np.mean([entry[k] for entry in vals], 0) for k in vals[0]}
              for name, vals in results.items()}
    rng = np.random.default_rng(157)
    contrasts = {}
    for a, b in [("A5", "A4"), ("extra_selector", "A4"), ("extra_adapter", "extra_selector"),
                 ("A7", "extra_selector"), ("A7", "extra_adapter"), ("A7", "A4")]:
        contrasts[f"{a}_minus_{b}"] = {k: evc.interval(pooled[a][k]-pooled[b][k], rng)
                                        for k in ("fixed", "native", "masked", "informative", "full")}
    for arm in all_arms:
        contrasts[f"{arm}_within"] = {k: evc.interval(pooled[arm]["native"]-y, rng)
                                       for k, y in pooled[arm].items() if k != "native"}
    arrays = {f"{name}_{k}": np.stack([entry[k] for entry in vals]) for name, vals in results.items() for k in vals[0]}
    arrays.update({f"{name}_cue": np.stack(c) for name, c in cues.items()})
    np.savez_compressed(args.out / "extensions_outcomes.npz", **arrays)
    report = {"columns": ["raw", "position"], "seconds": acq.now()-start,
              "adapter_evaluations_excluding_latency": calls, "base_evaluations_excluding_latency": 45*len(batch["q"]),
              "means": {k: evc.means(y) for k, y in pooled.items()}, "seedwise": seedwise,
              "cue_pair": {k: float(np.mean(c)) for k, c in cues.items()}, "contrasts": contrasts,
              "latency": timing}
    (args.out / "extensions_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("means", report["means"])


if __name__ == "__main__":
    main()
