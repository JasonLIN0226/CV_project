"""A real, tiny CPU vs MPS audit before any local full-size fit."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.prepare_data import acquisition_crossover_local as stage
from scripts.train_scorer import acquisition_crossover_local as local_fit
from scripts.train_scorer.acquisition_pusht_mps import ExactBatch, X, timestamp

A, W = X.A, X.W
OUT = stage.ROOT / "runs" / stage.LOCAL
ARGS = SimpleNamespace(work=stage.DATA, out=stage.ROOT / "runs" / stage.BASE)


def check_files():
    log = json.loads((OUT / "assets.json").read_text())
    if log["source"] != A.sha(Path(stage.__file__)) or len(log["files"]) != 54:
        raise ValueError("Unexpected staged files")
    for name, record in log["files"].items():
        file = stage.DATA / name
        if file.stat().st_size != record["bytes"] or A.sha(file) != record["sha256"]:
            raise ValueError("Transfer changed "+name)
    print("Verified staged files", len(log["files"]), log["bytes"], flush=True)


def compare(x, y, atol=1e-5, rtol=1e-5):
    torch.testing.assert_close(x.detach().cpu(), y.detach().cpu(), atol=atol, rtol=rtol)
    return float((x.detach().cpu()-y.detach().cpu()).abs().max())


def bench():
    device = torch.device("mps")
    torch.manual_seed(113)
    rows = torch.arange(64, device=device)
    d = dict(p=torch.randn(64, 57, 128).to(device), actions=torch.randn(64, 68, 2).to(device), q=56-rows%7)
    costs = {t: torch.rand(64, (t-A.R+1)*(t-A.R)//2).to(device) for t in range(X.F.FIRST, 57)}
    model = X.F.R.Scorer().to(device)
    graph = ExactBatch(d, costs, True)
    opt = torch.optim.AdamW(model.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY)
    for i in range(3):
        start = timestamp(device)
        opt.zero_grad(set_to_none=True)
        loss = graph.loss(model, rows).mean()
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        print("Full synthetic batch", i, timestamp(device)-start, loss.item(), g.item(),
              torch.mps.driver_allocated_memory()/1e9, flush=True)


def tiny(version, device, count):
    torch.manual_seed(113)
    if version == "synthetic":
        ix = torch.arange(count)
        q = torch.linspace(50, 56, count).long()
        d = dict(p=torch.randn(count, 57, 128), actions=torch.randn(count, 68, 2), q=q)
        costs = {t: torch.rand(count, (t-A.R+1)*(t-A.R)//2) for t in range(X.F.FIRST, 57)}
        details = dict(queries=0, pairs=0)
    else:
        raw, ref, b, recent, adapter, _, _ = W.restore(stage.DATA, version, 17, torch.device("cpu"))
        y = X.targets(ARGS, version, "train", raw, "cpu")[0]
        ix = torch.linspace(0, len(raw["q"])-1, count).long()
        d = {k: v[ix] for k, v in raw.items()}
        costs, details = X.tables(d, {k: v[ix] for k, v in y.items()}, b, recent, adapter, ref[ix])
    model = X.F.R.Scorer()
    local = copy.deepcopy(model).to(device)
    ids = torch.arange(count)
    out = dict(variant=version, rows=ix.tolist(), queries=details["queries"], pairs=details["pairs"],
               torch=str(torch.__version__), device=str(device))
    states = torch.stack((ids, d["q"], ids*0, ids*0+1, d["q"]-A.R), 1)
    held = X.held_costs(d["q"], costs, False)
    labels = X.F.targets({t: held[t] for t in d["q"].unique().tolist()}, states)
    ce, mobile = copy.deepcopy(model), copy.deepcopy(model).to(device)
    X.ce_fit(ce, d, states, labels, 113, count, 30)
    local_fit.ce_fit(mobile, local_fit.design(d, states, device), labels.to(device), 113, count, 30)
    out["ce_update_rms"] = float(torch.cat([(a.cpu()-b.cpu()).detach().flatten() for a, b in
                                             zip(ce.parameters(), mobile.parameters())]).square().mean().sqrt())
    if out["ce_update_rms"] > 5e-6:
        raise ValueError(out)
    device_data = {k: v.to(device) for k, v in d.items()}
    device_cost = {k: v.to(device) for k, v in costs.items()}
    optimizers = [torch.optim.AdamW(m.parameters(), lr=A.DP.LR, weight_decay=A.DP.DECAY) for m in (model, local)]
    for mixed in (False, True):
        graph = ExactBatch(device_data, device_cost, mixed)
        graph_cpu = ExactBatch(d, costs, mixed)
        fields = {}
        rows = ids.to(device)
        with torch.no_grad():
            f = torch.cat([A.features(d, ids, d["q"].clamp_max(t), torch.arange(t-A.R+1)[None].minimum(
                d["q"][:, None].clamp_max(t)-A.R)) for t in sorted(costs)], 1)
            fields["features"] = compare(f, graph.features(rows))
            logits = torch.cat([X.logits(model, d, ids, t)[0] for t in sorted(costs)], 1)
            fields["logits"] = compare(logits, graph.logits(local, graph.features(rows)), 2e-5)
            fields["cpu_loss"] = compare(graph_cpu.loss(model, ids), X.risk(model, d, costs, ids, mixed))
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        expected = X.risk(model, d, costs, ids, mixed)
        expected.mean().backward()
        start = timestamp(device)
        value = graph.loss(local, rows)
        value.mean().backward()
        fields["seconds"] = timestamp(device)-start
        fields["loss"] = compare(value, expected)
        fields["gradient"] = max(compare(a.grad, b.grad, 2e-5, 1e-4) for a, b in
                                 zip(model.parameters(), local.parameters()))
        for m, opt in zip((model, local), optimizers):
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
        fields["update_rms"] = float(torch.cat([(a.cpu()-b.cpu()).detach().flatten() for a, b in
                                                zip(model.parameters(), local.parameters())]).square().mean().sqrt())
        if fields["update_rms"] > 5e-6:
            raise ValueError(fields)
        out["mixed" if mixed else "terminal"] = fields
        local.load_state_dict(model.state_dict())
        print(version, mixed, fields, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--bench", action="store_true")
    opts = parser.parse_args()
    if opts.bench:
        bench()
        raise SystemExit
    if opts.synthetic:
        tiny("synthetic", torch.device(opts.device), opts.count)
        raise SystemExit
    check_files()
    result = [tiny(v, torch.device(opts.device), opts.count) for v in ("v5b", "v5c")]
    target = OUT / f"parity_{opts.device}_{opts.count}.json"
    if not target.exists():
        X.write_json(target, dict(assets=A.sha(OUT / "assets.json"), script=A.sha(Path(__file__)),
                                  core=A.sha(stage.ROOT / "scripts/train_scorer/acquisition_pusht_mps.py"),
                                  checks=result))
