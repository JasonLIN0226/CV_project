"""Post-fit development forecasts and exact B3 diagnostics for neutral PushT."""
import fcntl
import os
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.evaluate.optimization_pusht_nodes import EPOCHS, transitions
from scripts.train_scorer import acquisition_delay as D

A, P, X, F = D.A, D.P, D.X, D.F
METRICS = ("terminal", "early", "mixed", "hit", "stochastic_terminal", "stochastic_early", "stochastic_mixed")
PANELS = ("native", "long")


def inputs(args, version, seed, fit, device):
    d, b, y, meta = P.native(args, version, "validation", device)
    receipt = P.read(args.out/version/"validation_banks.json")
    if receipt["neutral"] != meta or receipt["script"] != P.digest(Path(P.__file__)):
        raise ValueError("Unexpected validation input")
    root = args.work / X.T.SOURCE / version
    (base, adapter), source = X.T.restore(root, seed, device)
    if source["checkpoint_sha256"] != fit["signature"]["origin"]:
        raise ValueError("Frozen world model changed")
    digests = {}
    diagnostics = {}
    for split in P.SPLITS:
        name = f"diagnostic_{split}"
        path = args.work/args.out.name/version/(name+".pt")
        digests[name] = P.digest(path)
        if P.read(args.out/version/(name+".json"))["sha256"] != digests[name]:
            raise ValueError("Diagnostic metadata changed")
        diagnostics[split] = A.load(path, device)
    info = diagnostics["validation"]
    if (info["groups"] != P.read(root/"groups.json") or len(set(info["groups"])) != 32
            or set(info["groups"]) & set(diagnostics["train"]["groups"])):
        raise ValueError("Misaligned training or development split")
    torch.testing.assert_close(info["q"], d["q"])
    stats = {}
    ref, calls = A.terminal_table(d, b, base, adapter)
    terminal = ref.mean(-1)
    costs, stats["native"] = X.tables(d, y, b, base, adapter, terminal)
    stats["native"]["reference_pairs"] = calls
    edited = D.load_bank(args, version, "long", receipt, device)
    others, stats["long"] = D.shifted(d, edited, b, base, adapter, terminal)
    longer = torch.arange(3, device=device).expand(len(d["q"]), -1)
    if not (longer[:, -1] < info["native"][:, -1]).all():
        raise ValueError("No delay increase")
    panels = dict(native=(d, costs, info["native"]), long=({**d, "p":edited["p"]}, others, longer))
    return panels, diagnostics, dict(tables=stats, source=meta, diagnostics=digests, banks=receipt["banks"])


@torch.no_grad()
def score(model, d, costs, marks, verify=False):
    q = d["q"]
    rows = torch.arange(len(q), device=q.device)
    pools, kept = X.W.rollout(d, rows, model)
    mass = torch.ones((len(q), 1), device=q.device)
    values = torch.zeros(len(q), 2, 2, device=q.device)
    for t in sorted(costs):
        mem = pools[:, t+1-F.FIRST, :2] if t < max(costs) else kept
        greedy = costs[t][rows, F.pair_id(mem[:, 0], mem[:, 1])]
        logits, branch = X.logits(model, d, rows, t)
        mass = transitions(logits.softmax(-1), branch, mass, costs[t].shape[1])
        stochastic = (mass * costs[t]).sum(1)
        weight = torch.stack(((q == t).float(), (q > t)/(q-F.FIRST).clamp_min(1)), 1)
        values += torch.stack((greedy, stochastic), 1)[:, :, None] * weight[:, None]
    torch.testing.assert_close(mass.sum(1), torch.ones_like(q, dtype=mass.dtype), atol=2e-5, rtol=0.)
    greedy, stochastic = values.unbind(1)
    hit = (kept[:, :, None] == marks[:, None]).any(2).any(1)
    if verify:
        torch.testing.assert_close(kept, A.streaming(d, rows, model))
        for mixed in (False, True):
            expected = X.risk(model, d, costs, rows, mixed)
            torch.testing.assert_close(stochastic.mean(1) if mixed else stochastic[:, 0],
                                       expected, atol=2e-5, rtol=1e-5)
    result = torch.stack((greedy[:, 0], greedy[:, 1], greedy.mean(1), hit.float(),
                          stochastic[:, 0], stochastic[:, 1], stochastic.mean(1)), 1)
    return result, kept


@torch.no_grad()
def credit(model, d, costs, marks, mixed):
    """Decompose the gradient at cue arrival. Keep network contributions from all clocks."""
    q = d["q"]
    last = marks[:, -1]
    n, device = len(q), q.device
    if ((last < 2) | (last+A.R > q) | (q <= F.FIRST)).any():
        raise ValueError("Invalid cue or clock")
    rows = torch.arange(n, device=device)
    future, nodes = 0., {}
    for t in range(int(q.max()), F.FIRST-1, -1):
        logits, branch = X.logits(model, d, rows, t)
        prob = logits.softmax(-1)
        i, j = F.pairs(t-A.R+1, device)
        final = (q == t)[:, None]
        early = ((q > t)/(q-F.FIRST))[:, None]
        survive = (i == last[:, None]) | (j == last[:, None])
        immediate = torch.stack((costs[t]*final, costs[t]*early, survive*final), -1)
        children = (immediate+future)[:, branch]
        future = (prob[..., None] * children).sum(2)
        nodes[t] = prob, children

    columns = ["keep", "survives", "final_gain", "early_penalty", "entropy", "reach_01", "marked_pair"]
    columns.extend(f"{name}_{k}" for name in ("p", "centered", "gradient", "abs_gradient", "final", "early")
                   for k in range(3))
    natural = torch.zeros(n, len(columns), device=device)
    standard = torch.zeros_like(natural)
    mass = torch.ones(n, 1, device=device)
    model.zero_grad(set_to_none=True)
    norms, trajectory = [], []
    for t in sorted(nodes):
        p, children = nodes.pop(t)
        i, j, _, branch = A.DP.geometry(t, device)
        reach = mass * (q >= t)[:, None]
        centered = children[..., :2] - (p[..., None]*children[..., :2]).sum(2, keepdim=True)
        delta = centered.mean(-1) if mixed else centered[..., 0]
        local = p*delta
        gradient = reach[..., None]*local/n
        with torch.enable_grad():
            logits, _ = X.logits(model, d, rows, t)
            parts = torch.autograd.grad(logits, tuple(model.parameters()), gradient)
        norms.append(sum(v.square().sum() for v in parts).sqrt())
        for param, part in zip(model.parameters(), parts):
            if param.grad is None:
                param.grad = part
            else:
                param.grad.add_(part)
        ent = -(p * p.clamp_min(1e-30).log()).sum(2)
        seen = ((marks[:, :, None] == i) | (marks[:, :, None] == j)).any(1)
        trajectory.append(torch.stack((reach.sum(), (reach*seen).sum(), (reach*ent).sum(),
                                       gradient.abs().sum())))
        keep = children[:, :, :2].mean(2)
        drop = children[:, :, 2]
        scalar = torch.stack((p[:, :, :2].sum(-1), (p[:, :, :2]*children[:, :, :2, 2]).sum(2),
                              drop[..., 0]-keep[..., 0], keep[..., 1]-drop[..., 1],
                              ent, reach[:, :1].expand_as(ent), seen.float()), -1)
        terms = torch.cat((scalar, p, delta, local, local.abs(), centered[..., 0], centered[..., 1]), -1)
        now = (last+A.R == t)[:, None]
        natural += now * (reach[..., None] * terms).sum(1)
        standard += now * terms[:, 0]
        mass = transitions(p, branch, mass, costs[t].shape[1])
    torch.testing.assert_close(natural[:, 1], future[:, 0, 2], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(natural[:, 7:10].sum(1), torch.ones(n, device=device), atol=2e-5, rtol=0.)
    parameter_norm = sum(v.grad.square().sum() for v in model.parameters()).sqrt()
    trace = torch.stack(trajectory)
    visits, occupied, entropy, absolute = trace.sum(0)
    summary = dict(parameter_norm=float(parameter_norm), mean_entropy=float(entropy/visits),
                   marked_occupancy=float(occupied/visits), logit_l1=float(absolute),
                   sum_of_clock_norms=float(torch.stack(norms).sum()))
    for label, sample in (("natural", natural), ("standard", standard)):
        means = dict(zip(columns, sample.mean(0).tolist()))
        means["conditional_survival"] = means["survives"]/means["keep"] if means["keep"] else None
        summary[label] = means
    return dict(summary=summary, columns=columns, natural=natural.tolist(), standard=standard.tolist(),
                delay=(q-A.R-last).tolist(), expected=future[:, 0].tolist(), gradient_norms=torch.stack(norms).tolist(),
                trace=trace.tolist(), trace_columns=["visits", "marked", "entropy", "absolute_gradient"])


def run(args):
    sys.addaudithook(A.block_private)
    version, seed, actor = D.identity(args.task)
    path, out = D.paths(args)
    device = torch.device("cuda")
    start = A.timer(device)
    with (path/"fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            raise FileExistsError(out)
        fit = P.read(path/"fit.json")
        sig = fit["signature"]
        if ((sig["version"], sig["seed"], sig["actor"]) != (version, seed, actor)
                or sig["code"]["train"] != P.digest(Path(D.__file__))
                or sig["gpu"] != torch.cuda.get_device_name() or sig["protocol"] != P.digest(args.out/"protocol.md")
                or fit["panel"] != P.digest(path/"panel.pt")):
            raise ValueError("Changed fit or code")
        panels, diagnostics, info = inputs(args, version, seed, fit, device)
        train, costs = A.load(path/"panel.pt", device)
        torch.testing.assert_close(train["q"], diagnostics["train"]["q"][:D.PANEL])
        marks = diagnostics["train"]["native"][:D.PANEL]
        model = F.R.Scorer().to(device).eval()
        scores, details, summaries = {}, {}, {}
        loaded = A.timer(device)
        score_seconds = credit_seconds = 0.
        for name, metrics in fit["metrics"].items():
            details[name], summaries[name] = {}, {}
            epochs = []
            for epoch, digest in enumerate(metrics["hashes"]):
                tick = A.timer(device)
                ck = path/name/f"epoch_{epoch:02d}.pt"
                if P.digest(ck) != digest:
                    raise ValueError("Changed selector checkpoint")
                model.load_state_dict(A.load(ck, device))
                entries = [score(model, *data, verify=epoch in (0, 30)) for data in panels.values()]
                epochs.append(torch.stack([torch.cat((y, idx.float()), 1) for y, idx in entries]))
                stop = A.timer(device)
                score_seconds += stop-tick
                if epoch in EPOCHS:
                    row = credit(model, train, costs, marks, metrics["objective"] == "mixed")
                    details[name][str(epoch)] = row
                    summaries[name][str(epoch)] = row["summary"]
                    credit_seconds += A.timer(device)-stop
            scores[name] = torch.stack(epochs).cpu().numpy()
            if scores[name].shape != (31, 2, 96, len(METRICS)+2) or not np.isfinite(scores[name]).all():
                raise ValueError("Invalid epoch metrics")
            print(name, scores[name][-1, 0, :, :7].mean(0), A.timer(device)-start)
        arrays = path/"epochs.npz"
        with arrays.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, **scores)
        arrays.with_suffix(".tmp").replace(arrays)
        X.write_json(path/"diagnostics.json", details)
        metadata = dict(fit=fit, development=info, families=diagnostics["validation"]["groups"],
                        panels=list(panels), columns=list(METRICS)+["first", "second"], scores=P.digest(arrays),
                        final={k: v[-1].tolist() for k,v in scores.items()},
                        learning={k: v[:, :, :, :len(METRICS)].mean(2).tolist() for k,v in scores.items()},
                        credit=summaries, full_credit=P.digest(path/"diagnostics.json"), script=P.digest(Path(__file__)),
                        job=os.environ["SLURM_JOB_ID"], setup_seconds=loaded-start, score_seconds=score_seconds,
                        credit_seconds=credit_seconds, seconds=A.timer(device)-start)
        X.write_json(out, metadata)
        print("Saved", out)


if __name__ == "__main__":
    run(D.parse())
