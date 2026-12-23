"""Paired cross-attention adaptation and exact joint selector–reader optimization."""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch import nn

from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_rounds as C

W = A.WIDTH
HEADS = 4
D = W // HEADS


class Attention(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.view = base.view
        self.query = nn.Linear(W, W)
        self.memory = nn.Sequential(nn.Linear(A.RANK+3, W), nn.GELU(), nn.Linear(W, 2*W))
        self.head = nn.Sequential(nn.Linear(2*W, W), nn.GELU(), nn.Linear(W, W), nn.GELU(),
                                  nn.Linear(W, 2*A.RANK))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def attention(self, ctx, mem):
        x = self.view(ctx)
        query = self.query(x).view(len(x), 1, HEADS, D)
        k, v = self.memory(mem).view(len(x), mem.shape[1], 2, HEADS, D).unbind(2)
        logits = (query * k).sum(-1) / math.sqrt(D)
        return x, logits, v

    def forward(self, ctx, mem, mask):
        x, logits, v = self.attention(ctx, mem)
        valid = mask[..., None]
        weights = logits.masked_fill(~valid, -1e9).softmax(1) * valid
        pooled = (weights[..., None] * v).sum(1).flatten(1)
        return self.head(torch.cat((x, pooled), -1)).reshape(-1, 2, A.RANK)

    def pairs(self, ctx, mem, i, j):
        x, logits, v = self.attention(ctx, mem)
        left = (logits[:, i] - logits[:, j]).sigmoid()[..., None]
        pooled = (left * v[:, i] + (1-left) * v[:, j]).flatten(2)
        return self.head(torch.cat((x[:, None].expand(-1, len(i), -1), pooled), -1)).reshape(len(x), len(i), 2, A.RANK)


def cost(d, b, base, reader, rows, stop):
    t = d["q"][rows]
    ctx = A.context(d, rows, t)
    idx = torch.arange(stop - A.R + 1, device=t.device)
    i, j = A.DP.geometry(stop+1, t.device)[:2]
    mask = idx[None, :] <= t[:, None] - A.R
    idx = idx[None, :].expand(len(t), -1).masked_fill(~mask, 0)
    history = A.slots(d, rows, t, idx, mask)
    if isinstance(reader, Attention):
        delta = reader.pairs(ctx, history, i, j)
    else:
        v = reader.memory(history)
        first, second = v[:, i], v[:, j]
        x = reader.view(ctx)[:, None].expand(-1, len(i), -1)
        hidden = torch.cat((x, (first+second)*.5, torch.maximum(first, second)), -1)
        delta = reader.head(hidden).reshape(len(t), len(i), 2, A.RANK)
    pred = base(ctx)[:, None] + delta
    value = A.mse(pred, d["y"][rows, None], d["squared"][rows, None], b)
    return value.masked_fill(~mask[:, j, None], 0.)


@torch.no_grad()
def table(d, b, base, reader):
    t = d["q"]
    stop = int(t.max())
    rows = torch.arange(len(t), device=t.device)
    return torch.cat([cost(d, b, base, reader, batch, stop) for batch in rows.split(A.BATCH)])


def loss_for_batch(d, b, base, reader, actor, rows, local, stop):
    if actor is None:
        t = d["q"][rows]
        idx = torch.zeros((len(t), 2), dtype=torch.long, device=t.device)
        mask = torch.zeros_like(idx, dtype=torch.bool)
        ctx = A.context(d, rows, t)
        pred = base(ctx) + reader(ctx, A.slots(d, rows, t, idx, mask), mask)
        return A.mse(pred, d["y"][rows], d["squared"][rows], b).mean()
    scores = cost(d, b, base, reader, rows, stop).mean(-1)
    batch = {k: d[k][rows] for k in ("q", "p", "actions")}
    return A.risk(actor, batch, scores, local, stop).mean()


def joint(d, b, base, reader, actor, seed, train_base):
    device = d["q"].device
    start = A.timer(device)
    n = len(d["q"])
    stop = int(d["q"].max())
    if n % A.BATCH or device.type != "cuda":
        raise ValueError("Complete batches on GPU required")
    local = torch.arange(A.BATCH, device=device)
    rows = local.clone()
    base.train(train_base).requires_grad_(train_base)
    reader.train().requires_grad_(True)
    predictor = list(reader.parameters()) + (list(base.parameters()) if train_base else [])
    groups = [{"params": predictor, "lr": 1e-4}]
    if actor is not None:
        actor.train().requires_grad_(True)
        groups.append({"params": list(actor.parameters()), "lr": 1e-3})
    params = [p for g in groups for p in g["params"]]
    trainable = sum(p.numel() for p in params)

    def perform():
        for p in params:
            p.grad = None
        loss = loss_for_batch(d, b, base, reader, actor, rows, local, stop)
        loss.backward()
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            perform()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = perform()
    history = []
    for r in range(1, 4):
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        for epoch in range(C.EPOCHS):
            gen = torch.Generator().manual_seed(seed + 41353*r + 1000*epoch)
            total = torch.zeros((), device=device)
            for batch in torch.randperm(n, generator=gen).to(device).split(A.BATCH):
                rows.copy_(batch)
                graph.replay()
                for g in groups:
                    torch.nn.utils.clip_grad_norm_(g["params"], 1.)
                opt.step()
                total.add_(loss.detach())
            history.append(total.item()*A.BATCH/n)
            if not math.isfinite(history[-1]):
                raise ValueError("Joint risk diverged")
        print("Block", r, history[-1], A.timer(device)-start)
    for model in (base, reader, actor):
        if model is not None:
            model.eval().requires_grad_(False)
    pairs = sum(math.comb(t - A.R + 1, 2) for t in d["q"].tolist())
    padded = n*math.comb(stop - A.R + 1, 2)
    return dict(mse=history, updates=len(history)*n//A.BATCH, trainable=trainable,
                reader_calls=n*len(history), adapter_calls=(pairs if actor else n)*len(history),
                padded_adapter_calls=(padded if actor else n)*len(history),
                seconds=A.timer(device)-start)


def fit_attention(d, b, path, seed):
    base, _, _ = C.restore(path, d["q"].device)
    torch.manual_seed(seed+200)
    model = Attention(base).to(d["q"].device)
    empty = copy.deepcopy(model)
    learnable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stats = {"empty": A.fit_reader(d, b, empty, seed, "empty", base),
             "shared": A.fit_reader(d, b, model, seed, "diverse", base)}
    for k in ("shared", "empty"):
        stats[k]["trainable"] = learnable
    start = A.timer(d["q"].device)
    costs = table(d, b, base, model).mean(-1)
    stats["costs"] = dict(seconds=A.timer(d["q"].device)-start, reader_calls=len(d["q"]), adapter_calls=costs.numel(),
                          feasible=sum(math.comb(q-A.R+1, 2) for q in d["q"].tolist()))
    actor, stats["selector"] = A.train_selector(d, costs, A.SEEDS[seed])
    return dict(base=base.state_dict(), adapter=model.state_dict(), empty=empty.state_dict(),
                actor=actor.state_dict(), stats=stats)


def fit_joint(d, b, path, seed, arm):
    base, reader, actor = C.restore(path, d["q"].device)
    if arm == "joint_empty":
        reader.load_state_dict(A.load(path / "reader.pt", d["q"].device)["empty"])
        actor = None
    stats = joint(d, b, base, reader, actor, A.SEEDS[seed], arm != "joint_adapter")
    return dict(base=base.state_dict(), adapter=reader.state_dict(),
                actor=actor.state_dict() if actor is not None else None, stats=stats)


@torch.no_grad()
def evaluate(d, b, models, path, groups, control):
    suffix = "_control" if control else ""
    stream = {**d, "q": d["q"] - (20 if control else 0),
              **{k: d[k+suffix] for k in ("target", "y", "squared")}}
    base, reader, empty, actor = models
    t = stream["q"]
    dev = t.device
    rows = torch.arange(len(t), device=dev)
    donor = A.donors(groups, t)
    ctx = A.context(stream, rows, t)
    recent = base(ctx)
    scores, raw = {}, {}
    fifo, mask = A.slot_indices(t, "fifo")
    first = torch.arange(2, device=dev).expand(len(t), -1)
    masked = torch.zeros_like(mask)

    def score(key, idx, valid, policy, src):
        mem = A.slots(stream, src, t, idx, valid)
        pred = recent + policy(ctx, mem, valid)
        diff = pred @ b["basis"].T + b["offset"] - stream["target"]
        scores[key] = diff.square().mean(-1)
        raw[key] = (diff*b["std"]).square().mean(-1)

    score("masked", first, masked, reader, rows)
    if empty is not None:
        score("empty", first, masked, empty, rows)
    maximum = 0.
    timing = {}
    kept = {}
    if actor is not None:
        held = {"fifo": fifo, "first": first, "spread": torch.stack((first[:, 0], fifo[:, 1]), 1),
                "diversity": A.streaming(stream, rows), "common": torch.tensor(path, device=dev),
                "own": A.streaming(stream, rows, actor)}
        values = table(stream, b, base, reader)
        for name, idx in held.items():
            score(name, idx, mask, reader, rows)
            estimated = values[rows, A.F.pair_id(idx[:, 0], idx[:, 1])]
            maximum = max(maximum, float((estimated - scores[name]).abs().max()))
            kept[name] = idx.tolist()
        score("swap", held["own"], mask, reader, donor)
        count = (t-A.R+1)*(t-A.R)//2
        scores["reservoir"] = values.sum(1) / count[:, None]
        scores["stochastic"] = torch.stack(
            [A.risk(actor, stream, values[:, :, h], rows, int(t.max())) for h in range(2)], -1)
        raw_scores, random_scores = [], []
        for r in range(len(t)):
            i, j = A.F.pairs(int(t[r]) - A.R + 1, dev)
            idx = torch.stack((i, j), -1)
            ok = torch.ones_like(idx, dtype=torch.bool)
            mem = A.slots(stream, rows[r].expand(len(idx)), t[r].expand(len(idx)), idx, ok)
            pred = recent[r] + reader(ctx[r].expand(len(idx), -1), mem, ok)
            diff = pred @ b["basis"].T + b["offset"] - stream["target"][r]
            raw_scores.append((diff * b["std"]).square().mean(-1))
            random_scores.append(diff.square().mean(-1))
        raw_values = nn.utils.rnn.pad_sequence(raw_scores, batch_first=True)
        maximum = max(maximum, float((values - nn.utils.rnn.pad_sequence(random_scores, batch_first=True)).abs().max()))
        if maximum > 5e-5:
            raise ValueError(f"Readout mismatch {maximum}")
        raw["reservoir"] = raw_values.sum(1)/count[:, None]
        raw["stochastic"] = torch.stack(
            [A.risk(actor, stream, raw_values[:, :, h], rows, int(t.max())) for h in range(2)], -1)
        timing["selector"] = A.elapsed(lambda: A.streaming(stream, rows, actor), dev)
    valid = mask if actor is not None else masked
    timing["reader"] = A.elapsed(lambda: base(ctx) + reader(ctx, A.slots(stream, rows, t, fifo, valid), valid), dev)
    return dict(mse={key: v.tolist() for key, v in scores.items()}, max_decode_error=maximum,
                raw_mse={key: v.tolist() for key, v in raw.items()}, kept=kept, batch_latency_ms=timing)


def resolve(path, saved, arm, device):
    base, reader, _ = C.restore(path, device)
    base.load_state_dict(saved["base"])
    empty = None
    if arm == "A5":
        reader = Attention(base).to(device)
        empty = Attention(base).to(device)
        empty.load_state_dict(saved["empty"])
    reader.load_state_dict(saved["adapter"])
    actor = None if saved["actor"] is None else A.F.R.Scorer().to(device).eval()
    if actor is not None:
        actor.load_state_dict(saved["actor"])
    return base, reader.eval(), empty, actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=["v5b", "v5c"], required=True)
    parser.add_argument("--seed", type=int, choices=A.SEEDS, required=True)
    args = parser.parse_args()
    fitting = True

    def before(event, params):
        if fitting:
            C.guard(event, params)
        else:
            A.block_private(event, params)
    sys.addaudithook(before)
    device = torch.device("cuda")
    root = args.work / args.version
    path = root / f"reader_{args.seed}"
    dest = path / "additional"
    dest.mkdir(exist_ok=True)
    out = args.out / args.version / f"additional_{args.seed}.json"
    if out.exists():
        raise FileExistsError(out)
    old = json.loads((path / "fit.json").read_text())
    for file, expected in old["checkpoint_sha256"].items():
        if A.sha(path / file) != expected:
            raise ValueError(f"Changed checkpoint {file}")
    if A.sha(root / "train.pt") != old["inputs"] or A.sha(root / "bases.pt") != old["bases"]:
        raise ValueError("A input changed")
    b = A.load(root / "bases.pt", device)
    d = A.read_train(root / "train.pt", device)
    arms = ("A5", "joint_empty", "joint_adapter", "A7")
    signature = dict(origin=old["checkpoint_sha256"], training=old["inputs"], version=args.version, seed=args.seed,
                     selector=A.SEEDS[args.seed], core=A.sha(Path(A.__file__)), script=A.sha(Path(__file__)),
                     torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    for arm in arms:
        file = dest / (arm + ".pt")
        if file.exists():
            if A.load(file, "cpu")["signature"] != signature:
                raise ValueError("Resume mismatch")
            continue
        print("Start", arm, signature)
        if arm == "A5":
            saved = fit_attention(d, b, path, args.seed)
        else:
            saved = fit_joint(d, b, path, args.seed, arm)
        saved.update(signature=signature, job=os.environ.get("SLURM_JOB_ID"))
        A.F.atomic_save(saved, file)
        print("Done", arm)
        del saved
    del d
    fitting = False
    provenance = json.loads((out.parent / "inputs.json").read_text())
    if A.sha(root / "validation.pt") != provenance["validation"]["sha256"]:
        raise ValueError("Development input mismatch")
    val = A.load(root / "validation.pt", device)
    groups = json.loads((root / "groups.json").read_text())
    common = json.loads((out.parent / f"reader_{args.seed}.json").read_text())
    if common["families"] != groups or common["train"]["checkpoint_sha256"] != signature["origin"]:
        raise ValueError("A4 selector or development order changed")
    output = dict(**signature, families=groups, arms={})
    for arm in arms:
        saved = A.load(dest / (arm + ".pt"), device)
        models = resolve(path, saved, arm, device)
        result = dict(training=saved["stats"], fit_job=saved["job"])
        for clock in ("terminal", "control"):
            result[clock] = evaluate(val, b, models, common[clock]["kept"]["A4"], groups, clock == "control")
            print(arm, clock, result[clock]["max_decode_error"])
        output["arms"][arm] = result
    out.with_suffix(".tmp").write_text(json.dumps(output, allow_nan=False) + "\n")
    out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    main()
