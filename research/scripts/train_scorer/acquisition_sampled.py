"""Matched A6 observed-future risk with sampled, own-policy deletions."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import acquisition_learned as runner
from scripts.train_scorer import acquisition_learned_targets as H

A, F, X = H.A, H.F, H.X
PATHS = 16
ARMS = ("cold_mixed_sampled", "terminal_mixed_sampled")


def sources():
    return [H.__file__, *H.sources(), A.DP.__file__, X.P.__file__, X.T.__file__]


def estimate(steps, uniform, forced=None):
    """Each step supplies pre-deletion logits, the transition table and weighted costs."""
    paths = uniform.shape[2]
    if paths < 2:
        raise ValueError("Leave-one-out baseline needs two or more paths")
    idx = torch.arange(uniform.shape[1], device=uniform.device)[:, None]
    state = torch.zeros_like(uniform[0], dtype=torch.long)
    logs, losses = [], []
    for k, (scores, branch, price) in enumerate(steps):
        logp = scores[idx, state].log_softmax(-1)
        if forced is None:
            cdf = logp.detach().exp()[..., :2].cumsum(-1)
            action = (uniform[k, ..., None] >= cdf).long().sum(-1)
        else:
            action = forced[k]
        logs.append(logp.gather(2, action[..., None]).squeeze(-1))
        state = branch[state, action]
        losses.append(price[idx, state])
    observed = torch.stack(losses).detach()
    returns = observed.flip(0).cumsum(0).flip(0)
    baseline = (returns.sum(-1, keepdim=True) - returns) / (paths - 1)
    logp = torch.stack(logs)
    return (logp * (returns - baseline)).sum(0).mean(1), returns[0], logp.detach()


def surrogate(model, d, costs, rows, uniform):
    q = d["q"][rows]
    steps = ((*X.logits(model, d, rows, t), costs[t][rows] * X.B.weights(q, t, True)[:, None])
             for t in sorted(costs))
    return estimate(steps, uniform)


def exact_check():
    """Integrate both independent samples, including their leave-one-out baselines."""
    rng = torch.Generator().manual_seed(12013)
    device = torch.device("cpu")
    actions = torch.cartesian_prod(*[torch.arange(3)] * 6).view(-1, 2, 3).permute(2, 0, 1)
    steps = []
    for t, weight in zip(range(F.FIRST, F.FIRST+3), (.25, .25, .5)):
        branch = A.DP.geometry(t, device)[-1]
        logits = torch.randn(len(branch), 3, generator=rng, dtype=torch.float64, requires_grad=True)
        price = weight * torch.rand(int(branch.max())+1, generator=rng, dtype=torch.float64)
        steps.append((logits, branch, price))
    value = 0.
    for logits, branch, price in reversed(steps):
        value = (logits.softmax(-1) * (price + value)[branch]).sum(-1)
    tiled = [(l.expand(actions.size(1), -1, -1), b, p.expand(actions.size(1), -1)) for l, b, p in steps]
    score, returns, logs = estimate(tiled, torch.zeros_like(actions), actions)
    prob = logs.sum((0, 2)).exp()
    torch.testing.assert_close(prob.sum(), torch.ones_like(value[0]), atol=1e-12, rtol=0)
    torch.testing.assert_close(prob @ returns.mean(1), value[0], atol=1e-12, rtol=0)
    params = [x[0] for x in steps]
    exact = torch.autograd.grad(value[0], params)
    sampled = torch.autograd.grad(prob @ score, params)
    torch.testing.assert_close(exact, sampled, atol=1e-12, rtol=0)
    return max(float((x-y).abs().max()) for x, y in zip(exact, sampled))


def refine(net, d, costs, actor, order):
    device = d["q"].device
    start = A.timer(device)
    net.train().requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)
    rows = torch.arange(A.BATCH, device=device)
    tape = torch.full((len(costs), A.BATCH, PATHS), .5, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            net.zero_grad(set_to_none=True)
            surrogate(net, d, costs, rows, tape)[0].mean().backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    net.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        obj, risks, _ = surrogate(net, d, costs, rows, tape)
        obj.mean().backward()
    tape.uniform_(generator=torch.Generator(device=device).manual_seed(130010))
    graph.replay()
    reference, values, _ = surrogate(net, d, costs, rows, tape)
    gradients = torch.autograd.grad(reference.mean(), list(net.parameters()))
    torch.testing.assert_close(risks, values, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close([p.grad for p in net.parameters()], list(gradients), atol=2e-6, rtol=1e-4)
    peak = max(float((p.grad-g).abs().max()) for p, g in zip(net.parameters(), gradients))
    rng = torch.Generator(device=device).manual_seed(actor + 51000)
    updates, curve = 0, []
    for epoch, indices in enumerate(order):
        total = torch.zeros((), device=device)
        for batch in indices.to(device).split(A.BATCH):
            rows.copy_(batch)
            tape.uniform_(generator=rng)
            graph.replay()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            total.add_(risks.detach().mean())
            updates += 1
        curve.append(total.item()*A.BATCH/len(d["q"]))
        print("Sampled", epoch+1, curve[-1], A.timer(device)-start)
    if updates != 1350 or not np.isfinite(curve).all():
        raise ValueError("Unexpected sampled training")
    net.eval().requires_grad_(False)
    return dict(seconds=A.timer(device)-start, updates=updates, mse=curve, paths=PATHS, capture_max_error=peak,
                uniform_seed=actor+51000, sampled_paths=updates*A.BATCH*PATHS)


def train(refs):
    check = exact_check()
    d, actor = refs.d, refs.actor
    device = d["q"].device
    y, source = X.targets(refs.cross, refs.version, "train", d, device)
    if source != refs.original["signature"]["train"]:
        raise ValueError("Changed labels")
    costs, obs = X.tables(d, y, refs.b, refs.base, refs.adapter, refs.terminal)
    if any(obs[key] != refs.original["training_tables"][key] for key in ("queries", "pairs")):
        raise ValueError("Changed decision tables")
    data = {k: d[k] for k in H.I.INPUTS}
    order = torch.stack([torch.randperm(len(d["q"]), generator=torch.Generator().manual_seed(actor+1000*e))
                         for e in range(A.DP.EPOCHS)])
    control = refs.original["arms"]["terminal_mixed_DP"]
    logs = {}
    for key in ARMS:
        torch.manual_seed(actor)
        net = F.R.Scorer().to(device)
        if key.startswith("cold_"):
            initial = X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))
        else:
            path = refs.prev / "terminal_B0.pt"
            initial = A.sha(path)
            if (initial != refs.original["arms"]["terminal_B0"]["sha256"]
                    or initial != control["initial_sha256"]):
                raise ValueError("Changed supervised start")
            net.load_state_dict(A.load(path, device))
        info = refine(net, data, costs, actor, order)
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError("Nonfinite model")
        file = refs.folder / (key + ".pt")
        F.atomic_save(net.state_dict(), file)
        logs[key] = dict(**info, initial_sha256=initial, parameters=A.count(net), sha256=A.sha(file),
                         actual_mac=control["actual_mac"])
    return dict(arms=logs, observed=obs, order_sha256=X.digest(order), gradient_max_difference=check)


def evaluate(folder, fit, d, costs):
    scores = {}
    for key in ARMS:
        net = F.R.Scorer()
        net.load_state_dict(A.load(folder / (key+".pt"), "cpu"))
        scores[key] = X.evaluate(net.eval().to(d["q"].device), d, costs)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--task", type=int, choices=range(6), required=True)
    parser.set_defaults(arm="sampled")
    runner.train(parser.parse_args(), sys.modules[__name__])
