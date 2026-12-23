"""Matched L2M-style full-forecast imitation in the two-slot PushT experiment."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_rounds as C
from scripts.train_scorer import acquisition_pusht_transfer as T

TRANSFER = "acquisition_transfer_20261212"
INPUTS = {"p", "q", "actions"}


def inputs(path, device):
    source = A.read_train(path, device)
    return {k: source[k] for k in INPUTS}


@torch.no_grad()
def reference(d, base, reader):
    t = d["q"]
    rows = torch.arange(len(t), device=t.device)
    idx, valid = A.slot_indices(t, "full")
    ctx = A.context(d, rows, t)
    return base(ctx) + reader(ctx, A.slots(d, rows, t, idx, valid), valid)


@torch.no_grad()
def build(d, b, base, reader):
    if set(d) != INPUTS:
        raise ValueError("Only model inputs permitted")
    device = d["q"].device
    start = A.timer(device)
    full = reference(d, base, reader)
    target = full @ b["gram"]
    synthetic = dict(d, y=target, squared=(target*full).sum(-1))
    ref_time = A.timer(device)-start
    start = A.timer(device)
    costs, calls = A.terminal_table(synthetic, b, base, reader)
    seconds = A.timer(device)-start
    minimum = float(costs.min())
    if minimum < -5e-5:
        raise ValueError("Nonpositive Gram cost exceeds rounding tolerance")
    mismatch = T.verify(synthetic, b, base, reader, costs, calls)
    stats = dict(reader_calls=len(full), adapter_calls=calls, seconds=seconds, reference_seconds=ref_time,
                 full_reader_calls=len(full), full_adapter_calls=len(full), check_error=mismatch,
                 check_pair_calls=len(full), min_unclamped=minimum, clamped=int((costs < 0).sum()))
    return costs.clamp_min(0.), full, stats


@torch.no_grad()
def direct_check(d, b, base, reader, table, full):
    dev = full.device
    rows = torch.arange(min(4, len(full)), device=dev)
    t = d["q"][rows]
    ctx = A.context(d, rows, t)
    recent = base(ctx)
    peak = 0.
    checks = 0
    for r in range(len(rows)):
        n = int(t[r]) - A.R + 1
        dense = torch.arange(n, device=dev)[None]
        valid = torch.ones_like(dense, dtype=torch.bool)
        direct = recent[r] + reader(ctx[r:r+1], A.slots(d, rows[r:r+1], t[r:r+1], dense, valid), valid)[0]
        torch.testing.assert_close(full[r], direct, atol=5e-5, rtol=1e-5)
        i, j = A.F.pairs(n, dev)
        ix = torch.tensor([0, len(j)//4, len(j)//2, 3*len(j)//4, len(j)-1], device=dev)
        pair = torch.stack((i[ix], j[ix]), 1)
        ok = torch.ones_like(pair, dtype=torch.bool)
        slots = A.slots(d, rows[r].expand(len(ix)), t[r].expand(len(ix)), pair, ok)
        pred = recent[r] + reader(ctx[r].expand(len(ix), -1), slots, ok)
        z = pred @ b["basis"].T + b["offset"]
        ref = direct @ b["basis"].T + b["offset"]
        explicit = (z-ref).square().mean(-1)
        torch.testing.assert_close(table[r, ix], explicit, atol=5e-5, rtol=1e-5)
        peak = max(peak, float((table[r, ix]-explicit).abs().max()))
        checks += len(ix)
    return dict(decoded_max=peak, decoded_pair_calls=checks, decoded_full_calls=len(rows),
                decoded_recent_calls=len(rows))


def identity(real, imitation, full, target):
    real, imitation, full, target = [x.double() for x in (real, imitation, full, target)]
    avg = lambda x: x.mean(-1)
    r, i = avg((real-target).square()), avg((imitation-target).square())
    tr, ti = avg((real-full).square()), avg((imitation-full).square())
    cross = 2*avg((real-imitation)*(full-target))
    delta = r-i
    gap = delta-(tr-ti)-cross
    torch.testing.assert_close(gap, torch.zeros_like(gap), atol=1e-10, rtol=0)
    return dict(real_to_reference=tr, imitation_to_reference=ti, reference_to_target=avg((full-target).square()),
                delta_real=delta, delta_imitation=tr-ti, cross=cross, residual=gap)


def check(work):
    import unittest
    from scripts.train_scorer.acquisition_pusht_test import InputTests
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(InputTests))
    if not result.wasSuccessful():
        raise RuntimeError("DP checks failed")
    sys.addaudithook(C.guard)
    random = [torch.randn(6, 2, 1024) for _ in range(4)]
    identity(*random)
    for version in ("v5b", "v5c"):
        root = work / version
        b = A.load(root / "bases.pt", "cpu")
        d = {k: x[:4] for k, x in inputs(root / "train.pt", "cpu").items()}
        for seed in A.SEEDS:
            (base, reader), _ = T.restore(root, seed, "cpu")
            table, full, stats = build(d, b, base, reader)
            stats.update(direct_check(d, b, base, reader, table, full))
            print("Verified imitation", version, seed, stats)
    print("All imitation checks passed")


@torch.no_grad()
def evaluate(val, b, base, reader, actor, groups, prior, clock):
    source = prior[clock]
    suffix = "" if clock == "terminal" else "_control"
    t = val["q"] - (20 if suffix else 0)
    d = {**val, "q": t}
    target = d["target"+suffix]
    dev = t.device
    rows = torch.arange(len(t), device=dev)
    donors = A.donors(groups, t)
    if source["clocks"] != t.tolist() or source["donors"] != donors.tolist():
        raise ValueError("Query or donor changed")
    idx = A.streaming(d, rows, actor)
    if not ((idx[:, 0] < idx[:, 1]) & (idx[:, 0] >= 0) & (idx[:, 1] <= t - A.R)).all():
        raise ValueError("Illegal greedy paths")
    ctx = A.context(d, rows, t)
    recent = base(ctx)
    dense, valid = A.slot_indices(t, "full")
    teacher = recent + reader(ctx, A.slots(d, rows, t, dense, valid), valid)
    teacher = teacher @ b["basis"].T + b["offset"]
    valid = torch.ones_like(idx, dtype=torch.bool)
    swap = recent + reader(ctx, A.slots(d, donors, t, idx, valid), valid)
    swapped = swap @ b["basis"].T + b["offset"]
    empty = torch.zeros_like(valid)
    blank = recent + reader(ctx, A.slots(d, rows, t, idx, empty), empty)
    masked = blank @ b["basis"].T + b["offset"]
    real_path = torch.tensor(source["kept"]["own"], device=dev)
    paths = {k: torch.tensor(v, device=dev) for k, v in source["kept"].items()}
    paths["imitation"] = idx
    scores, raw, actual, imitated = [], [], [], []
    for r in range(len(t)):
        n = int(t[r]) - A.R + 1
        i, j = A.F.pairs(n, dev)
        pair = torch.stack((i, j), -1)
        ok = torch.ones_like(pair, dtype=torch.bool)
        mem = A.slots(d, rows[r].expand(len(i)), t[r].expand(len(i)), pair, ok)
        pred = recent[r] + reader(ctx[r].expand(len(i), -1), mem, ok)
        forecast = pred @ b["basis"].T + b["offset"]
        actual.append(forecast[A.F.pair_id(*real_path[r])].clone())
        imitated.append(forecast[A.F.pair_id(*idx[r])].clone())
        error = forecast - target[r]
        scores.append(error.square().mean(-1))
        raw.append((error*b["std"]).square().mean(-1))
    actual, imitated = torch.stack(actual), torch.stack(imitated)
    info = identity(actual, imitated, teacher, target)
    counts = (t-A.R+1)*(t-A.R)//2
    latency = dict(selector=A.elapsed(lambda: A.streaming(d, rows, actor), dev),
                   reader=A.elapsed(lambda: base(ctx) + reader(ctx, A.slots(d, rows, t, idx, valid), valid), dev))
    out = dict(identity={k: x.tolist() for k, x in info.items()}, kept=idx.tolist(), clocks=t.tolist(),
               donors=donors.tolist(), batch_latency_ms=latency,
               evaluation=dict(recent=len(t), full_reference=len(t), feasible_pairs=int(counts.sum()),
                               swapped=len(t), masked=len(t), path_recomputations=0))
    for key, series, scale in (("mse", scores, 1.), ("raw_mse", raw, b["std"])):
        table = pad_sequence(series, batch_first=True)
        values = {name: table[rows, A.F.pair_id(path[:, 0], path[:, 1])] for name, path in paths.items()}
        values["reservoir"] = table.sum(1)/counts[:, None]
        values["masked"] = ((masked-target)*scale).square().mean(-1)
        values["A6"] = ((teacher-target)*scale).square().mean(-1)
        errors = []
        for name, z in values.items():
            if name != "imitation":
                old = torch.tensor(source[key][name], device=dev)
                torch.testing.assert_close(z, old, atol=5e-5, rtol=1e-5)
                errors.append((z-old).abs().max())
        values["imitation_swap"] = ((swapped-target)*scale).square().mean(-1)
        values["imitation_stochastic"] = torch.stack([
            A.risk(actor, d, table[:, :, h], rows, int(t.max())) for h in range(2)], -1)
        out[key] = {name: z.tolist() for name, z in values.items()}
        out[key+"_agreement"] = float(torch.stack(errors).max())
    return out


def run(args):
    fitting = True

    def guard(event, params):
        if fitting:
            C.guard(event, params)
        else:
            A.block_private(event, params)
    sys.addaudithook(guard)
    device = torch.device("cuda")
    root = args.work / args.version
    dest = args.save / args.version / f"reader_{args.seed}"
    out = args.out / args.version / f"imitation_{args.seed}.json"
    dest.mkdir(exist_ok=True, parents=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists() or (dest / "fit.json").exists():
        raise FileExistsError("Preserve completed fits")
    (base, reader), origin = T.restore(root, args.seed, device)
    frozen = [p.clone() for m in (base, reader) for p in m.parameters()]
    b = A.load(root / "bases.pt", device)
    d = inputs(root / "train.pt", device)
    table, full, stats = build(d, b, base, reader)
    stats.update(direct_check(d, b, base, reader, table, full))
    print("Target verification", stats)
    A.F.atomic_save(table, dest / "terminal.pt")
    A.F.atomic_save(full, dest / "reference.pt")
    actor, metrics = A.train_selector(d, table.mean(-1), A.SEEDS[args.seed])
    for k in ("seed", "updates", "trainable", "epochs", "states_per_epoch"):
        if metrics[k] != origin["A4"][k]:
            raise ValueError("Selector settings changed")
    trained = [p for m in (base, reader) for p in m.parameters()]
    if any(p.requires_grad or not torch.equal(p, prev) for p, prev in zip(trained, frozen)):
        raise ValueError("Reader changed")
    A.F.atomic_save(actor.state_dict(), dest / "selector.pt")
    fit = dict(job=os.environ.get("SLURM_JOB_ID"), version=args.version, seed=args.seed, selector=metrics,
               gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), partition=os.environ.get("SLURM_JOB_PARTITION"),
               train_sha256=origin["inputs"], bases_sha256=origin["bases"], origin=origin["checkpoint_sha256"],
               source=A.sha(Path(__file__)), core=A.sha(Path(A.__file__)), transfer_source=A.sha(Path(T.__file__)),
               costs=stats, checkpoints={k: A.sha(dest/k) for k in ("terminal.pt", "reference.pt", "selector.pt")})
    (dest / "fit.json").write_text(json.dumps(fit, allow_nan=False, indent=2)+"\n")
    del d, table, full
    fitting = False
    path = args.out.parent / TRANSFER / args.version / f"transfer_{args.seed}.json"
    real = json.loads(path.read_text())
    groups = json.loads((root / "groups.json").read_text())
    if A.sha(root / "validation.pt") != real["validation_sha256"] or real["families"] != groups:
        raise ValueError("Development mismatch")
    prior = real["fit"]
    for k in ("seed", "version", "core", "train_sha256", "bases_sha256", "origin"):
        if fit[k] != prior[k]:
            raise ValueError(f"Transfer mismatch for {k}")
    if fit["transfer_source"] != prior["source"] or stats["adapter_calls"] != prior["costs"]["adapter_calls"]:
        raise ValueError("Transfer code or forecast counts changed")
    val = A.load(root / "validation.pt", device)
    result = dict(fit=fit, families=groups, paired_sha256=A.sha(path), validation_sha256=real["validation_sha256"],
                  hardware_match=fit["gpu"] == prior["gpu"], torch_match=fit["torch"] == prior["torch"])
    for clock in T.CLOCKS:
        result[clock] = evaluate(val, b, base, reader, actor, groups, real, clock)
        print(clock, result[clock]["mse_agreement"])
    out.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False)+"\n")
    out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, choices=list(A.SEEDS))
    parser.add_argument("--version", choices=["v5b", "v5c"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.work)
    else:
        run(args)
