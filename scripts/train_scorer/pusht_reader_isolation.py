"""Privileged PushT reader isolation. No selector fitting or confirmation."""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch

from bounded_memory.environments.pusht import train_pusht_cog_predictor as P
from scripts.prepare_data import acquisition_pusht as Prep
from scripts.train_scorer import acquisition_pusht as A

AXES = (("ordinary", "paired"), ("random", "cue"), ("residual", "integrated"))
SEEDS = (17, 29, 43)
SOURCE = "acquisition_pusht_20261212"
EP = 60
BS = 64


def guard(event, args):
    Prep.block_private(event, args)
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(args[0])).name
        if name in ("validation.pt", "groups.json", "diagnostic.json", "controls.json", "round_scores.json"):
            raise PermissionError(name)


def rows_from_archive(archive, key, selected, total):
    """Read only requested row ranges from a compressed or stored NPY member."""
    with archive.open(key+".npy") as f:
        version = np.lib.format.read_magic(f)
        if version not in ((1, 0), (2, 0)):
            raise ValueError("Unsupported NPY version")
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        if fortran or dtype.hasobject or shape[0] != total:
            raise ValueError(f"Incompatible row layout {key}")
        start = f.tell()
        size = int(math.prod(shape[1:]))
        out = np.empty((len(selected), *shape[1:]), dtype=dtype)
        cursor = 0
        for run in np.split(selected, np.flatnonzero(np.diff(selected) != 1)+1):
            count = size * len(run)
            f.seek(start+int(run[0])*size*dtype.itemsize)
            values = np.frombuffer(f.read(count*dtype.itemsize), dtype=dtype)
            out[cursor:cursor+len(run)] = values.reshape(len(run), *shape[1:])
            cursor += len(run)
        return out


def archive(path, split):
    with np.load(path, allow_pickle=False) as z, ZipFile(path) as archive:
        labels = z["split"]
        sel = np.flatnonzero(labels == split)
        if not set(labels) <= {"train", "validation"} or not len(sel):
            raise ValueError("Unexpected archive split")
        take = lambda k: rows_from_archive(archive, k, sel, len(labels))
        q = take("q")
        row = np.arange(len(q))
        d = {"q": torch.from_numpy(q).long(), "gram": torch.from_numpy(z["gram"])}
        for name in ("p", "actions", "marker"):
            d[name] = torch.from_numpy(take(name))
        for name in ("y", "squared"):
            d[name] = torch.from_numpy(take(name)[row, q])
        meta = dict(family=take("family").tolist(), ids=take("id").tolist(),
                    checkpoint=str(z["predictor_sha256"].item()), dim=int(z["dim"].item()))
        if split == "validation":
            d["delta"] = torch.from_numpy(z["val_future"] - z["val_current"][:, None])
    return d, meta


def load(args, seed, split):
    v = args.version
    path = args.work / SOURCE / v
    name = Prep.VERSIONS[v]["corpus"]
    index = args.source / name / "observation_index.json"
    info = json.loads((args.out.parent / SOURCE / v / "inputs.json").read_text())
    if info["index"] != A.sha(index) or info["source"] != name:
        raise ValueError("Unexpected source index")
    if A.sha(path / (split+".pt")) != info[split]["sha256"] or A.sha(path / "bases.pt") != info["basis_sha256"]:
        raise ValueError("Acquisition artifacts changed")
    rows = [r for r in json.loads(index.read_text())["records"] if r["split"] == split]
    oldpath = args.work / "pusht_feedback_20261211" / v / f"seed_{seed}" / "pack.npz"
    hist, meta = archive(oldpath, split)
    if meta["ids"] != [r["id"] for r in rows] or meta["family"] != [r["family_id"] for r in rows]:
        raise ValueError("Episode or family order changed")
    n = len(rows)
    if n != (2880 if split == "train" else 96) or len(set(meta["ids"])) != n or meta["dim"] != 5120:
        raise ValueError("Unexpected sample dimensions")
    groups = np.asarray(meta["family"])
    ids = torch.tensor(np.stack([np.flatnonzero(groups==f) for f in sorted(set(groups))]))
    if tuple(ids.shape) != (n//3, 3):
        raise ValueError("Family grouping changed")
    b = A.load(path / "bases.pt", "cpu")
    neutral = A.read_train(path / "train.pt", "cpu") if split=="train" else A.load(path / "validation.pt", "cpu")
    q = neutral["q"]
    if not torch.equal(q, hist["q"]) or q.tolist() != [r["query_frame"] for r in rows]:
        raise ValueError("Clocks do not match")
    if neutral["p"].shape != hist["p"].shape or neutral["p"].shape[-1] != 128 or info["horizons"] != [6, 12]:
        raise ValueError("Projection or horizon mismatch")
    if tuple(hist["y"].shape) != (n, 2, 128) or tuple(hist["squared"].shape) != (n, 2):
        raise ValueError("Invalid target shape")
    hist["actions"] = hist["actions"][:, :neutral["actions"].shape[1]]
    torch.testing.assert_close(neutral["actions"], hist["actions"], rtol=0, atol=0)
    marker = hist.pop("marker").bool()
    if not (marker.sum(1) == 3).all():
        raise ValueError("Expected exactly three marked timestamps")
    marks = torch.nonzero(marker)[:, 1].reshape(n, 3)
    cue = marks[:, [0, -1]]
    if not (cue[:, 1] <= q-A.R).all() or not (marks[ids] == marks[ids[:, :1]]).all():
        raise ValueError("Timing mismatch")
    if not torch.isfinite(hist["p"]).all() or not torch.isfinite(hist["y"]).all():
        raise ValueError("Historical inputs not finite")
    gram = hist.pop("gram")
    torch.testing.assert_close(gram, torch.eye(128), atol=5e-5, rtol=0)
    signature = dict(index=info["index"], ordinary_data=info[split]["sha256"], ordinary_basis=info["basis_sha256"],
                     historical_basis=meta["checkpoint"], episodes=n,
                     order=hashlib.sha256(json.dumps(meta["ids"]).encode()).hexdigest(),
                     paired_inputs=hashlib.sha256(hist["p"].numpy().tobytes()).hexdigest(),
                     paired_y=hashlib.sha256(hist["y"].numpy().tobytes()).hexdigest(),
                     markers=hashlib.sha256(marker.numpy().tobytes()).hexdigest())
    data = {"ordinary": neutral, "paired": hist}
    bases = {"ordinary": b, "paired": dict(mean=b["mean"], gram=gram)}
    if split == "validation":
        if json.loads((path / "groups.json").read_text()) != meta["family"]:
            raise ValueError("Development groups changed")
        control = args.out.parent / "pusht_baselines_20261204" / v / f"seed_{seed}" / "controls.json"
        file = args.source / (name+"-ijepa") / "predictors" / f"seed_{seed}.pt"
        if A.sha(file) != meta["checkpoint"] or json.loads(control.read_text())["predictor_sha256"] != meta["checkpoint"]:
            raise ValueError("Historical decoder hash mismatch")
        old = torch.load(file, map_location="cpu", weights_only=False)["bases"]
        proj, offset, std = (torch.as_tensor(old[k], dtype=torch.float32) for k in ("out_basis","target_mean","std"))
        scale = std / b["std"]
        torch.testing.assert_close(proj.T @ proj, gram, atol=5e-5, rtol=0.)
        old_target = hist.pop("delta")
        torch.testing.assert_close((old_target-offset) @ proj, hist["y"], atol=1e-3, rtol=2e-5)
        torch.testing.assert_close(old_target*scale, neutral["target"], atol=1e-4, rtol=2e-5)
        signature.update(max_scale_difference=float((scale-1).abs().max()),
                         max_target_difference=float((old_target*scale-neutral["target"]).abs().max()))
        bases["paired"].update(basis=proj*scale[:, None], offset=offset*scale, std=b["std"])
    return data, bases, marker, cue, ids, meta["family"], signature


def plan(q, seed, epochs=EP):
    if len(q)%BS:
        raise ValueError("Unbalanced minibatch")
    rng = torch.Generator().manual_seed(seed+72091)
    n = q-A.R+1
    order, modes, pairs = [], [], []
    for epoch in range(epochs):
        gen = torch.Generator().manual_seed(seed+103*epoch)
        perm = torch.randperm(len(q), generator=gen)
        mode = torch.empty_like(q)
        mode[perm] = torch.arange(len(q))%4
        first = (torch.rand(len(n), generator=rng)*n).long()
        second = (torch.rand(len(n), generator=rng)*(n-1)).long()
        second += (second>=first).long()
        pair = torch.stack((first, second), 1).sort(1).values
        pair[mode==1, 0] = first[mode==1]
        order.append(perm)
        modes.append(mode)
        pairs.append(pair)
    return [torch.stack(x) for x in (order, modes, pairs)]


def exposure(modes, pairs, cue, use):
    mask = torch.stack((modes >= 1, modes >= 2), -1)
    if use:
        pairs = torch.where((modes==3)[..., None], cue[None], pairs)
    return pairs.masked_fill(~mask, 0), mask


def bank(d):
    rows = torch.arange(len(d["q"]))
    t = d["q"]
    idx, valid = A.slot_indices(t, "full")
    return A.context(d, rows, t), A.slots(d, rows, t, idx, valid)


def forward(model, ctx, mem, mask, base=None):
    if isinstance(model, P.Predictor):
        split = A.R*(A.RANK+2)
        slots = torch.cat((mem[..., :A.RANK], mem[..., -1:], mem[..., A.RANK:-1]), -1)
        return model(ctx[:, :split], slots, mask.float(), ctx[:, split:])
    return base + model(ctx, mem, mask)


def fit_reader(d, basis, features, seed, regime, schedule, base, epochs=EP):
    start = monotonic()
    ctx, memory = features
    order, indices, masks = schedule
    torch.manual_seed(seed if regime=="integrated" else seed+200)
    model = P.Predictor() if regime=="integrated" else A.Reader(True)
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    torch.manual_seed(seed+137)
    loss_log = []
    all_rows = torch.arange(len(ctx))[:, None]
    for epoch in range(epochs):
        valid = masks[epoch]
        slots = memory[all_rows, indices[epoch]].masked_fill(~valid[..., None], 0.)
        total = torch.zeros(())
        for rows in order[epoch].split(BS):
            x = forward(model, ctx[rows], slots[rows], valid[rows], base[rows] if base is not None else None)
            loss = A.mse(x, d["y"][rows], d["squared"][rows], basis).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach()
        sched.step()
        loss_log.append(float(total)*BS/len(ctx))
    if not np.isfinite(loss_log).all():
        raise ValueError("Nonfinite reader fit")
    info = dict(initial=initial, epochs=epochs, parameters=A.count(model), updates=epochs*len(ctx)//BS,
                predictions=epochs*len(ctx), loss=loss_log, seconds=monotonic()-start)
    return model.eval().requires_grad_(False), info


def location(args, seed):
    return args.work / args.out.name / args.version / f"seed_{seed}"


def schedules(q, seed, marker, cue):
    order, modes, pairs = plan(q, seed)
    by_exposure, summary = {}, {}
    for e in AXES[1]:
        idx, mask = exposure(modes, pairs, cue, e=="cue")
        if not ((idx <= (q-A.R)[None, :, None]) | ~mask).all() or (idx[..., 0][modes>=2] >= idx[..., 1][modes>=2]).any():
            raise ValueError("Infeasible memory")
        hit = (marker[torch.arange(len(q))[None, :, None], idx] & mask).any(-1)
        by_exposure[e] = (order, idx, mask)
        summary[e] = dict(any_hit=float(hit.float().mean()), intervention_hit=float(hit[modes==3].float().mean()),
                          both_hit=float(((marker[torch.arange(len(q))[None, :, None], idx] & mask).all(-1)).float().mean()),
                          intervention=int((modes==3).sum()), pairs=int((modes>=2).sum()))
    if not torch.equal(by_exposure["random"][1][modes!=3], by_exposure["cue"][1][modes!=3]):
        raise ValueError("Intervention changed background draws")
    if not torch.equal(by_exposure["random"][2], by_exposure["cue"][2]):
        raise ValueError("Different slot budgets")
    return by_exposure, summary


def write(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, allow_nan=False, indent=2)+"\n")
    temp.replace(path)


def fit(args):
    sys.addaudithook(guard)
    root = location(args, args.seed)
    root.mkdir(exist_ok=True, parents=True)
    out = args.out / args.version / f"fit_{args.seed}.json"
    if out.exists() or (root/"receipt.json").exists():
        raise FileExistsError("Preserve successful fits")
    data, bases, marker, cue, _, _, signature = load(args, args.seed, "train")
    schedule, coverage = schedules(data["ordinary"]["q"], args.seed, marker, cue)
    receipt = dict(version=args.version, seed=args.seed, job=os.environ.get("SLURM_JOB_ID"),
                   inputs=signature, script=A.sha(Path(__file__)), torch=str(torch.__version__),
                   pretraining={}, arms={}, exposure=coverage)
    for projection in AXES[0]:
        d, b = data[projection], bases[projection]
        features = bank(d)
        torch.manual_seed(args.seed)
        recent = A.Reader()
        pretrain = A.fit_reader(d, b, recent, args.seed, "recent")
        pretrain["parameters"] = A.count(recent)
        pretrain["frozen_calls"] = len(d["q"])
        base = recent(features[0]).detach()
        file = root / f"recent_{projection}.pt"
        A.F.atomic_save(recent.state_dict(), file)
        pretrain["checkpoint"] = A.sha(file)
        receipt["pretraining"][projection] = pretrain
        for e, regime in itertools.product(*AXES[1:]):
            name = "_".join((projection,e,regime))
            model, metrics = fit_reader(d, b, features, args.seed, regime, schedule[e],
                                        base if regime=="residual" else None)
            file = root / (name+".pt")
            A.F.atomic_save(model.state_dict(), file)
            metrics["checkpoint"] = A.sha(file)
            receipt["arms"][name] = metrics
            print(name, metrics["seconds"], metrics["loss"][-1])
    for regime in AXES[2]:
        if len({v["initial"] for k,v in receipt["arms"].items() if k.endswith(regime)}) != 1:
            raise ValueError("Initialization mismatch")
    write(root / "receipt.json", receipt)
    write(out, receipt)


def restore(model, file, digest):
    if A.sha(file) != digest:
        raise ValueError(f"Modified checkpoint {file}")
    model.load_state_dict(A.load(file, "cpu"))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def score(args):
    v = args.version
    out = args.out / v / "scores.json"
    if out.exists():
        raise FileExistsError(out)
    rows = torch.arange(96)
    results = dict(version=v, job=os.getenv("SLURM_JOB_ID"), script=A.sha(Path(__file__)), seeds={})
    for seed in SEEDS:
        root = location(args, seed)
        receipt = json.loads((root / "receipt.json").read_text())
        if receipt["script"] != results["script"] or receipt["seed"] != seed or receipt["version"] != v:
            raise ValueError("Run configuration changed")
        data, bases, marker, cue, ids, groups, signature = load(args, seed, "validation")
        for k in ("ordinary_basis","historical_basis","index"):
            if receipt["inputs"][k] != signature[k]:
                raise ValueError("Training decoder changed")
        if "groups" in results and results["groups"] != groups:
            raise ValueError("Seed alignment changed")
        results.update(groups=groups)
        sibling = torch.zeros_like(rows)
        sibling[ids] = ids.roll(1, 1)
        t = data["ordinary"]["q"]
        donor = A.donors(groups, t)
        fifo, valid = A.slot_indices(t, "fifo")
        modes = {"masked": (rows, cue, ~valid), "correct": (rows, cue, valid),
                 "swapped": (sibling, cue, valid), "donor": (donor, cue, valid), "fifo": (rows, fifo, valid)}
        target = data["ordinary"]["target"]
        block = {"alignment": signature, "arms": {}, "donor": donor.tolist(), "sibling": sibling.tolist()}
        for proj in AXES[0]:
            d,b = data[proj], bases[proj]
            ctx = A.context(d, rows, t)
            torch.testing.assert_close(ctx, ctx[sibling], atol=1e-4, rtol=0.)
            recent = restore(A.Reader(), root/f"recent_{proj}.pt", receipt["pretraining"][proj]["checkpoint"])
            base = recent(ctx)
            for e, regime in itertools.product(*AXES[1:]):
                name = "_".join((proj,e,regime))
                model = P.Predictor() if regime=="integrated" else A.Reader(True)
                model = restore(model, root/(name+".pt"), receipt["arms"][name]["checkpoint"])
                result = {"mse": {}, "raw": {}, "nearest": {}}
                for key, (src, idx, mask) in modes.items():
                    mem = A.slots(d, src, t, idx, mask)
                    coeff = forward(model, ctx, mem, mask, base if regime=="residual" else None)
                    forecast = coeff @ b["basis"].T + b["offset"]
                    diff = forecast-target
                    result["mse"][key] = diff.square().mean(-1).tolist()
                    result["raw"][key] = (diff*b["std"]).square().mean(-1).tolist()
                    dist = (forecast[ids][:,:,None]-target[ids][:,None]).double().square().mean((-1,-2))
                    winners = dist == dist.amin(-1, keepdim=True)
                    result["nearest"][key] = (winners.double()/winners.sum(-1,keepdim=True)).diagonal(
                        dim1=1,dim2=2).mean(1).tolist()
                block["arms"][name] = result
        results["seeds"][seed] = block
        print("Scored", v, seed, signature)
    write(out, results)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=["v5b", "v5c"], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--stage", choices=["check", "fit", "score"], required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse()
    if args.stage=="fit":
        fit(args)
    elif args.stage=="score":
        score(args)
    else:
        raise ValueError("Use the independent test script")
