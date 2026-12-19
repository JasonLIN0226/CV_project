"""Batch the exact two-slot recurrence across all clocks on CPU or Apple Silicon."""
import math
from time import monotonic

import torch
from torch.nn import functional as nf

from scripts.train_scorer import acquisition_pusht_crossover as X

A, F = X.A, X.F


def timestamp(device):
    if device.type == "mps":
        torch.mps.synchronize()
    return monotonic()


class ExactBatch:
    def __init__(self, data, costs, mixed):
        self.d = data
        device = data["q"].device
        ticks, slots, pools, branches, current = [], [], [], [], []
        for t in sorted(costs):
            i, j, idx, branch = A.DP.geometry(t, torch.device("cpu"))
            pools.append(len(ticks) + torch.stack((i, j, torch.full_like(i, len(idx)-1))))
            ticks.extend([t]*len(idx))
            slots.extend(idx.tolist())
            branches.append(branch.flatten().to(device))
            current.append(costs[t] * X.B.weights(data["q"], t, mixed)[:, None])
        self.t = torch.tensor(ticks, device=device)
        self.idx = torch.tensor(slots, device=device)
        self.pools = torch.cat(pools, dim=1).to(device)
        self.branch = branches
        self.current = torch.cat(current, dim=1)
        self.sizes = [b.numel() // 3 for b in branches]
        self.cols = [c.shape[1] for c in current]

    def features(self, rows):
        p = self.d["p"].index_select(0, rows)
        a = self.d["actions"].index_select(0, rows)
        ix = torch.arange(len(rows), device=rows.device)[:, None]
        t = self.t.minimum(self.d["q"][rows, None])
        idx = self.idx.minimum(t-A.R)
        z = p[ix, t]
        old = p[ix, idx]
        recent = p.unfold(1, A.R, 1).mean(-1)[ix, t-A.R+1]
        age = torch.log1p((t-idx).float())/math.log(65)
        first = torch.where((idx > 0).unsqueeze(-1), a[ix, (idx-1).clamp_min(0)], 0.)
        return torch.cat((old, old-z, z, recent, age.unsqueeze(-1), first, a[ix, t-1]), -1)

    def logits(self, model, x):
        h = model.phi(x)
        wi, wp = model.head[0].weight.chunk(2, dim=1)
        direct = nf.linear(h, wi, model.head[0].bias)
        shared = nf.linear(h, wp)/3
        pieces = []
        for block in self.pools.split(4096, dim=1):
            i, j, k = block.unbind()
            pool = shared.index_select(1, i)+shared.index_select(1, j)+shared.index_select(1, k)
            pieces.append(torch.cat([model.head[2](model.head[1](direct.index_select(1, ix)+pool))
                                     for ix in (i, j, k)], -1))
        return torch.cat(pieces, dim=1)

    def loss(self, model, rows):
        probs = self.logits(model, self.features(rows)).softmax(-1).split(self.sizes, 1)
        current = self.current.index_select(0, rows).split(self.cols, 1)
        future = 0.
        for p, c, indices in zip(reversed(probs), reversed(current), reversed(self.branch)):
            post = (c+future).index_select(1, indices).view_as(p)
            future = (p*post).sum(-1)
        return future[:, 0]


def refine(model, graph, seed):
    q = graph.d["q"]
    device = q.device
    start = timestamp(device)
    model.train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)
    history, updates = [], 0
    for epoch in range(A.DP.EPOCHS):
        gen = torch.Generator().manual_seed(seed + 1000*epoch)
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(q), generator=gen).to(device).split(A.BATCH):
            opt.zero_grad(set_to_none=True)
            loss = graph.loss(model, batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total.add_(loss.detach())
            updates += 1
            if updates in (1, 5):
                print("DP step", updates, loss.item(), timestamp(device)-start, flush=True)
        history.append(total.item()*A.BATCH/len(q))
        if not math.isfinite(history[-1]):
            raise ValueError("Invalid DP loss")
        print("DP epoch", epoch+1, history[-1], timestamp(device)-start, flush=True)
    if updates != 1350:
        raise ValueError("Unexpected update count")
    model.eval().requires_grad_(False)
    return dict(seconds=timestamp(device)-start, updates=updates, mse=history)
