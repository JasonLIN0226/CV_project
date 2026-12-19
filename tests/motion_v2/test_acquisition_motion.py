import json
from itertools import combinations

import numpy as np
import pytest
import torch

from scripts.prepare_data import acquisition_motion as prep
from scripts.train_scorer import acquisition_motion as acq


def sample():
    torch.manual_seed(29)
    return dict(x=torch.randn(3, 11, 128), y=torch.randn(3, 17, 128),
                q=torch.tensor([6, 9, 10]), act=torch.randn(3, 16, 2))


def test_legal_slot_and_mask():
    batch = sample()
    q = batch["q"]
    rows = torch.arange(3)
    slots = torch.full((3, 2), -1)
    x, mask = acq.memory(batch, rows, q, slots)
    assert not x.any() and not mask.any()
    ctx = acq.context(batch, rows, q)
    reader = acq.Residual()
    assert torch.equal(reader(ctx, (x, mask)), torch.zeros(3, 2, 128))
    for _ in range(64):
        indexes = acq.diverse(q, 7, None)
        assert (indexes < q[:, None] - 3).all()
        for row in indexes:
            kept = row[row >= 0]
            assert torch.equal(kept.unique(), kept)


def test_age_matched_replay_and_gradient():
    batch = sample()
    graph = acq.graph_for(7, "cpu")
    actor = acq.Selector()
    costs = torch.rand(3, 7, 7)
    logits = actor(batch, graph)
    greedy = acq.online(actor, batch)
    expected = acq.risk(logits, graph, batch["q"], costs)
    hard = acq.risk(logits, graph, batch["q"], costs, hard=True)
    torch.testing.assert_close(hard, costs[torch.arange(3), greedy[:, 0], greedy[:, 1]])
    brute = []
    lookup = {tuple(v): i for i, v in enumerate(graph["pool"].tolist())}
    for row, q in enumerate(batch["q"]):
        def f(i, j, a):
            if a+4 > q:
                return costs[row, i, j]
            p = logits[row, lookup[i, j, a]].softmax(-1)
            return p @ torch.stack([f(j, a, a+1), f(i, a, a+1), f(i, j, a+1)])
        brute.append(f(0, 1, 2))
    brute = torch.stack(brute)
    torch.testing.assert_close(expected, brute)
    g1 = torch.autograd.grad(expected.sum(), logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(brute.sum(), logits)[0]
    torch.testing.assert_close(g1, g2, rtol=1e-4, atol=1e-6)


def test_selector_uses_only_causal_views():
    batch = sample()
    actor = acq.Selector()
    graph = acq.graph_for(7, "cpu")
    ref = actor(batch, graph)
    for a in range(2, 7):
        changed = {k: v.clone() for k, v in batch.items()}
        changed["x"][:, a+5:] = -100
        changed["act"][:, a+1:] = 100
        changed["y"] *= -15
        keep = graph["pool"][:, 2] == a
        torch.testing.assert_close(actor(changed, graph)[:, keep], ref[:, keep])
    q = batch["q"]
    mutated = {k: v.clone() for k, v in batch.items()}
    for i, t in enumerate(q):
        mutated["x"][i, t+1:] = 10
    rows = torch.arange(3)
    torch.testing.assert_close(acq.context(mutated, rows, q), acq.context(batch, rows, q))


def test_unprivileged_projection_and_table(tmp_path):
    eid = "a"*24
    obs = tmp_path / "dataset/observations" / prep.SPLIT
    features = tmp_path / "features/episodes"
    obs.mkdir(parents=True)
    features.mkdir(parents=True)
    np.savez(obs / f"{eid}.npz", actions=np.ones((16, 2), np.float32), query=10)
    np.savez(features / f"{eid}.npz", features=np.ones((17, prep.DIM), np.float32))
    assert prep.load_one(tmp_path, eid)[2] == 10
    z = torch.randn(5, 17, 32)
    episodes = [(v, torch.randn(16, 2), 10) for v in z]
    transform = prep.fit(episodes, rank=8)
    pack = prep.pack(episodes, transform)
    assert set(pack) == {"x", "act", "q", "y"}
    pred = torch.randn_like(pack["y"])
    reconstruct = lambda x: (x*transform["ys"]) @ transform["basis"].T + transform["ym"]
    residual = (reconstruct(pack["y"]) - z).square().sum(-1)
    direct = (reconstruct(pred)-z).square().sum(-1)
    approx = residual + ((pred-pack["y"])*transform["ys"]).square().sum(-1)
    torch.testing.assert_close(direct, approx, atol=1e-4, rtol=1e-4)
    batch = sample()
    net = acq.Residual()
    torch.nn.init.normal_(net.out[-1].weight)
    base = acq.Recent()
    table, calls = acq.table(batch, base, net)
    assert calls == 3+15+21
    for row, q in enumerate(batch["q"]):
        r = torch.tensor([row])
        t = q[None]
        ctx = acq.context(batch, r, t)
        for i, j in combinations(range(int(q)-3), 2):
            delta = net(ctx, acq.memory(batch, r, t, torch.tensor([[i, j]])))
            true = (base(ctx)+delta-acq.targets(batch, r, t)).square().mean()
            torch.testing.assert_close(table[row, i, j], true, atol=1e-4, rtol=1e-4)
