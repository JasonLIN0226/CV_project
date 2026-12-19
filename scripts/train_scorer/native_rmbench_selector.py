"""Fit a Mem-0 window selector from demonstrations, keeping the M1 executor frozen.

The selector reads only the 30 chronological image vectors and the arrival.
Action imitation on demonstrations is a proxy, separate from executed success.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn, Tensor
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parents[2]
BUDGET, WIDTH, HIDDEN = 30, 2048, 64
SCHEMA = "mem0-m1-window-v1"
TASKS = ("observe_and_pickup", "put_back_block", "rearrange_blocks", "swap_blocks", "swap_T")
EPOCHS = (1, 3, 5)
LR, DECAY = 1e-3, 1e-4
SOURCE = "fbd96fc57adef6d2915034fdefbc3f85899873c2"
RELEASE = "cbad460ff0f6b19bd2dd20110bc1460a7b4c9931"
DEMO = "8494d9af7506cf1072184fe672843fe29b7b03f4"
WEIGHTS = "df149a0d27c85ad76217552c4005bee0094f6068fdb92bd9f6b256190f5aa09a"


class WindowScorer(nn.Module):
    """Shared per-item features and a mean-pooled deletion head, as in PushT."""

    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.GELU(),
                                 nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2*HIDDEN+2, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 1))
        rank = torch.arange(BUDGET, -1, -1, dtype=torch.float32)
        self.register_buffer("order", torch.stack((rank/BUDGET, rank == 0), -1), persistent=False)

    def project(self, x):
        return self.phi(F.layer_norm(x.detach().float(), (WIDTH,)))

    def scores(self, h):
        pooled = h.mean(-2, keepdim=True).expand_as(h)
        order = self.order.expand(*h.shape[:-1], 2)
        return self.head(torch.cat((h, pooled, order), -1)).squeeze(-1)

    def forward(self, candidates):
        return self.scores(self.project(candidates))


def initialize(seed, device):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        net = WindowScorer()
    return net.to(device)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save_selector(path, net, *, seed, epoch, data_sha256):
    state = {k:v.detach().cpu() for k,v in net.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError("Non-finite selector checkpoint")
    payload = dict(schema=SCHEMA, budget=BUDGET, width=WIDTH, state=state, seed=seed,
                   epoch=epoch, data_sha256=data_sha256, executor_sha256=WEIGHTS)
    with Path(path).open("xb") as stream:
        torch.save(payload, stream)


def read_selector(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data["schema"], data["budget"], data["width"], data["executor_sha256"]) != (
            SCHEMA, BUDGET, WIDTH, WEIGHTS):
        raise ValueError("Incompatible Mem-0 window checkpoint")
    net = initialize(0, "cpu")
    net.load_state_dict(data["state"], strict=True)
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Non-finite selector parameters")
    return net.eval().requires_grad_(False).to(device)


def load_selector(path, device):
    """Build a stateless candidate-only callback for native_mem0_window.window_eviction."""
    net = read_selector(path, device)
    target = net.order.device

    @torch.inference_mode()
    def choose_drop(candidates: Tensor) -> int:
        if candidates.shape != (BUDGET+1, WIDTH) or not candidates.is_floating_point():
            raise ValueError("Expected 31 chronological Mem-0 image vectors of width 2048")
        with torch.autocast(target.type, enabled=False):
            scores = net(candidates.to(target))
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Invalid window logits")
            return int(scores.argmax().item())

    return choose_drop


def queries(length):
    # Mem-0 reads before writing. A complete chunk must exclude the terminal repeat.
    return list(range(60, length-30, 30))


def validate(item, eid, provenance):
    split = item["split"]
    if (item["episode_id"] != eid or split != ("dev" if eid % 5 == 4 else "train") or
            item["task"] != TASKS[eid//50]):
        raise ValueError(f"Inconsistent episode identity, task or split at {eid}")
    meta = item["provenance"]
    if any(meta.get(k) != v for k,v in provenance.items()):
        raise ValueError(f"Feature provenance mismatch at {eid}")
    length = len(item["image"])
    if not queries(length) or list(item["queries"]) != queries(length):
        raise ValueError(f"Incorrect query schedule at {eid}")
    for key, size in (("image", WIDTH), ("text", WIDTH), ("state", 16), ("action", 16)):
        x = item[key]
        if (x.shape != (length, size) or not x.is_floating_point() or x.requires_grad
                or not torch.isfinite(x).all()):
            raise ValueError(f"Invalid {key} at {eid}")
    if not item["instruction"] or len(meta["demo_sha256"]) != 64 or meta["dtype"] != str(item["image"].dtype):
        raise ValueError(f"Incomplete feature metadata at {eid}")


def read_features(root, cache):
    provenance = dict(source=SOURCE, release=RELEASE, checkpoint_sha256=WEIGHTS,
                      config_sha256=digest(cache/"deploy_policy.yml"),
                      stats_sha256=digest(cache/"norm_stats.json"),
                      instructions_sha256=digest(cache/"task_instructions.json"))
    instructions = json.loads((cache/"task_instructions.json").read_text())["tasks"]
    splits = {"train": [], "dev": []}
    manifest, seen = [], {}
    for eid in range(250):
        path = root/f"episode_{eid:06d}.pt"
        blob = path.read_bytes()
        item = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
        validate(item, eid, provenance)
        if item["instruction"] != instructions[item["task"]]["global_task"]:
            raise ValueError(f"Unexpected instruction at {eid}")
        key = sha256(item["image"].contiguous().view(torch.uint8).numpy()).hexdigest()
        if key in seen:
            raise ValueError(f"Repeated image stream at {seen[key]} and {eid}")
        seen[key] = eid
        splits[item["split"]].append(item)
        manifest.append(dict(episode_id=eid, task=item["task"], split=item["split"],
                             length=len(item["image"]), queries=len(item["queries"]),
                             feature_sha256=sha256(blob).hexdigest(),
                             demo_sha256=item["provenance"]["demo_sha256"]))
    for split, count in (("train", 40), ("dev", 10)):
        if Counter(r["task"] for r in splits[split]) != dict.fromkeys(TASKS, count):
            raise ValueError(f"Expected {count} demonstrations per task for {split}")
    if sum(m["length"] for m in manifest) != 92520 or sum(m["queries"] for m in manifest) != 2455:
        raise ValueError("Expected the complete pinned M1 training bank")
    return splits, dict(source=provenance, demo_revision=DEMO, files=manifest)


def batches(episodes, batch_size, seed):
    groups = defaultdict(list)
    for i, episode in enumerate(episodes):
        groups[episode["queries"][-1]].append(i)
    rng = np.random.default_rng(seed)
    result = []
    for group in groups.values():
        rng.shuffle(group)
        result.extend(group[i:i+batch_size] for i in range(0, len(group), batch_size))
    rng.shuffle(result)
    return result


def sample_batch(net, episodes, indices, cost, paths, generator):
    from bounded_memory.methods.sampled_risk import sampled_risk

    device = net.order.device
    q = episodes[indices[0]]["queries"]
    if any(episodes[i]["queries"] != q for i in indices):
        raise ValueError("Group episodes by the last complete action query")
    # This projection acts separately on each vector. Only current candidates are gathered.
    image = torch.stack([episodes[i]["image"][:q[-1]] for i in indices]).to(device)
    codes = net.project(image)
    weights = codes.new_zeros(q[-1]-BUDGET)
    weights[torch.tensor(q, device=device)-BUDGET-1] = 1/len(q)
    global_rows = torch.tensor(indices, device=device)

    def logits(local, t, pool):
        return net.scores(codes[local[:, None], pool])

    def query(local, t, kept):
        return cost(global_rows[local], t, kept)

    return sampled_risk(logits, query, torch.arange(len(indices), device=device), weights,
                        budget=BUDGET, paths=paths, generator=generator, deduplicate=True)


def train_epoch(net, optimizer, episodes, cost, *, seed, epoch, batch_size, paths):
    graph = batches(episodes, batch_size, seed+epoch)
    rng = torch.Generator(device=net.order.device).manual_seed(seed+10000+epoch)
    total, norms = 0., []
    requests = calls = writes = 0
    start = perf_counter()
    net.train()
    for i, indices in enumerate(graph, 1):
        optimizer.zero_grad(set_to_none=True)
        risk = sample_batch(net, episodes, indices, cost, paths, rng)
        risk.loss.mean().backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)))
        optimizer.step()
        total += float(risk.loss.detach().sum())
        requests += risk.sampled_queries
        calls += risk.forecasts
        writes += risk.log_prob.numel()
        if i % 10 == 0 or i == len(graph):
            print(f"epoch {epoch} batch {i}/{len(graph)} head queries {calls} elapsed {perf_counter()-start:.1f}s",
                  flush=True)
    expected = paths*sum(len(e["queries"]) for e in episodes)
    if requests != expected or writes != expected*30 or not 0 < calls <= requests:
        raise RuntimeError("Training query or credit accounting mismatch")
    return dict(epoch=epoch, updates=len(graph), sampled_action_mse=total/len(episodes),
                grad_norm_mean=float(np.mean(norms)), grad_norm_max=max(norms),
                sampled_writes=writes, sampled_queries=requests, forecasts=calls,
                seconds=perf_counter()-start, order_sha256=sha256(json.dumps(graph).encode()).hexdigest())


@torch.no_grad()
def greedy_trace(net, images):
    """Record pre-read windows at eligible queries and every drop, including unscored tail writes."""
    x = images.to(net.order.device)
    eligible = set(queries(len(x)))
    slots = torch.arange(BUDGET, device=x.device)
    kept, memories, drops = slots, [], []
    for i in range(BUDGET, len(x)):
        if i in eligible:
            memories.append(kept)
        pool = torch.cat((kept, kept.new_full((1,), i)))
        drop = net(x[pool]).argmax()
        kept = pool[slots + (slots >= drop).long()]
        drops.append(drop)
    return torch.stack(memories), torch.stack(drops)


def summarize(rows):
    histogram = np.sum([r["drop_counts"] for r in rows], axis=0)
    slots = int(histogram.sum())
    base = float(np.mean([np.mean(r["fifo"]) for r in rows]))
    learned = float(np.mean([np.mean(r["selector"]) for r in rows]))
    return dict(episodes=len(rows), queries=sum(len(r["queries"]) for r in rows),
                fifo=base, selector=learned, selector_minus_fifo=learned-base,
                overflows=slots, evict_oldest=int(histogram[0]), reject_incoming=int(histogram[-1]),
                non_fifo=slots-int(histogram[0]), drop_counts=histogram.tolist(),
                changed_windows=sum(r["changed_windows"] for r in rows))


@torch.inference_mode()
def evaluate(net, episodes, cost, fifo=None):
    """Compare every affected complete query on the same demonstrations and flow draws."""
    start = perf_counter()
    net.eval()
    device = net.order.device
    rows, clocks, windows, histograms = [], [], [], []
    for i, episode in enumerate(episodes):
        q = episode["queries"]
        kept, drops = greedy_trace(net, episode["image"])
        rows.extend([i]*len(q))
        clocks.extend(q)
        windows.append(kept)
        histograms.append(torch.bincount(drops, minlength=BUDGET+1).tolist())
    ids = torch.tensor(rows, device=device)
    q = torch.tensor(clocks, device=device)
    t = q-BUDGET-1
    fixed = q[:, None] - BUDGET + torch.arange(BUDGET, device=device)
    kept = torch.cat(windows)
    if fifo is None:
        fifo = cost(ids, t, fixed).float().cpu()
    learned = cost(ids, t, kept).float().cpu()
    if fifo.shape != learned.shape or learned.shape != ids.shape or not torch.isfinite(learned+fifo).all():
        raise ValueError("Invalid development action errors")
    differs = (kept!=fixed).any(1).cpu()
    records, pos = [], 0
    for episode, hist in zip(episodes, histograms):
        part = slice(pos, pos+len(episode["queries"]))
        records.append(dict(task=episode["task"], episode_id=episode["episode_id"],
                            queries=episode["queries"], selector=learned[part].tolist(),
                            fifo=fifo[part].tolist(), drop_counts=hist, changed_windows=int(differs[part].sum())))
        pos = part.stop
    groups = {task:[r for r in records if r["task"] == task] for task in sorted({r["task"] for r in records})}
    # Validation episodes were seen by the frozen policy and are used for checkpoint selection.
    rng = np.random.default_rng(191223)
    draws = []
    for group in groups.values():
        delta = np.array([np.mean(r["selector"])-np.mean(r["fifo"]) for r in group])
        draws.append(rng.choice(delta, (10000, len(group))).mean(1))
    interval = np.percentile(np.mean(draws, axis=0), [2.5, 97.5]).tolist()
    return dict(overall=summarize(records), tasks={k:summarize(v) for k,v in groups.items()},
                episode_bootstrap95_delta=interval, episodes=records, seconds=perf_counter()-start), fifo


def write_json(path, obj):
    with path.open("x") as output:
        json.dump(obj, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def fit(splits, make_cost, out, *, seed, device, epochs, paths, batch_size, data_sha256):
    if epochs not in EPOCHS or paths < 2 or batch_size < 1:
        raise ValueError("Expected epochs in (1,3,5), paths >= 2 and positive batch size")
    net = initialize(seed, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    dev_cost = make_cost(splits["dev"], 0)
    fifo, train, reports = None, [], []
    for epoch in range(1, epochs+1):
        cost = make_cost(splits["train"], epoch)
        stats = train_epoch(net, optimizer, splits["train"], cost, seed=seed, epoch=epoch,
                            batch_size=batch_size, paths=paths)
        train.append(stats)
        write_json(out/f"train_{epoch}.json", stats)
        if epoch in EPOCHS:
            path = out/f"epoch_{epoch}.pt"
            save_selector(path, net, seed=seed, epoch=epoch, data_sha256=data_sha256)
            dev, fifo = evaluate(read_selector(path, device), splits["dev"], dev_cost, fifo)
            dev.update(epoch=epoch, checkpoint_sha256=digest(path), fifo_reused=epoch > 1)
            write_json(out/f"dev_{epoch}.json", dev)
            reports.append({key:dev[key] for key in (
                "epoch", "checkpoint_sha256", "overall", "tasks", "episode_bootstrap95_delta")})
            print("dev", epoch, dev["overall"], flush=True)
    best = min(reports, key=lambda d:(d["overall"]["selector"], d["epoch"]))
    selected = best["epoch"]
    summary = dict(selected_epoch=selected, selector_sha256=best["checkpoint_sha256"], checkpoints=reports,
                   criterion="Minimum mean per-episode dev action MSE, equally many episodes per task. Earliest tie.",
                   scope="Descriptive only. Base policy trained on all demos. Dev selects the checkpoint. "
                         "Intervals resample episodes within task without selection correction. No simulator success.")
    write_json(out/"dev.json", summary)
    write_json(out/"fit.json", dict(train=train, selected_epoch=selected,
               selector_sha256=best["checkpoint_sha256"], data_sha256=data_sha256,
               parameters=sum(p.numel() for p in net.parameters()), seed=seed, epochs=epochs,
               batch_size=batch_size, paths=paths, optimizer="AdamW", lr=LR, weight_decay=DECAY,
               clip_norm=1., budget=BUDGET, train_replicate="epoch", dev_replicate=0,
               train_queries=sum(r["forecasts"] for r in train),
               dev_queries=(1+len(reports))*best["overall"]["queries"]))
    content = (out/f"epoch_{selected}.pt").read_bytes()
    if sha256(content).hexdigest() != best["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    with (out/"selector.pt").open("xb") as stream:
        stream.write(content)
    print("selected", selected, best["checkpoint_sha256"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "cache", "features", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, choices=EPOCHS, default=5)
    parser.add_argument("--paths", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--head-batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.batch_size, args.head_batch_size) < 1 or args.paths < 2 or args.seed < 0:
        parser.error("Expected positive batch sizes, at least two paths and nonnegative seed")
    sys.path[:0] = [str(PROJECT), str(PROJECT/"src")]
    from scripts.evaluate import native_rmbench_features as features
    from bounded_memory.methods import sampled_risk

    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/"selector.pt").exists():
        parser.error("Use a new output directory for each run")
    splits, manifest = read_features(args.features, args.cache)
    sources = [Path(__file__).resolve(), Path(features.__file__), Path(sampled_risk.__file__)]
    manifest.update(code={p.name:digest(p) for p in sources}, torch=str(torch.__version__),
                    args={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()})
    write_json(args.out/"manifest.json", manifest)
    model = features.load_executor(args.root, args.checkpoint, args.cache, device=args.device)

    def make_cost(episodes, replicate):
        return features.ActionCost(model, episodes, seed=args.seed, replicate=replicate,
                                   batch_size=args.head_batch_size)

    fit(splits, make_cost, args.out, device=args.device, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, paths=args.paths, data_sha256=digest(args.out/"manifest.json"))


if __name__ == "__main__":
    main()
