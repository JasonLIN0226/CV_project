"""Independent Apple GPU replay of the cold, mixed A6 target comparison."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import sys

import torch

from scripts.train_scorer import acquisition_crossover_local as L
from scripts.train_scorer import acquisition_learned_targets as H

A, F, X, M, S = L.A, L.F, L.X, L.M, L.S
CPU, GPU = L.CPU, torch.device("mps")
NAME = "acquisition_learned_mac_20261213"
OUT, CACHE = S.ROOT / "runs" / NAME, S.ROOT / "build" / NAME
ARMS = ("cold_mixed_DP", "cold_mixed_imitate")


def weights(net):
    return X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))


def verify(net, d, costs):
    rows = torch.tensor([0, 1439, 2879])
    sub = {k: v[rows] for k, v in d.items()}
    tables = {k: v[rows] for k, v in costs.items()}
    ids = torch.arange(len(rows))
    ref, local = copy.deepcopy(net), copy.deepcopy(net).to(GPU)
    graph = M.ExactBatch({k: v.to(GPU) for k, v in sub.items()},
                         {k: v.to(GPU) for k, v in tables.items()}, True)
    expected = X.risk(ref, sub, tables, ids, True)
    actual = graph.loss(local, ids.to(GPU))
    expected.mean().backward()
    actual.mean().backward()
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)
    peak = 0.
    for a, b in zip(ref.parameters(), local.parameters()):
        torch.testing.assert_close(a.grad, b.grad.cpu(), atol=2e-5, rtol=1e-4)
        peak = max(peak, float((a.grad-b.grad.cpu()).abs().max()))
    return dict(rows=rows.tolist(), gradient=peak, loss=float((expected-actual.cpu()).detach().abs().max()))


def run(task):
    v, seed = L.W.TASKS[task]
    actor = A.SEEDS[seed]
    dest = CACHE / v / f"reader_{seed}"
    report = OUT / v / f"targets_{seed}.json"
    dest.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists():
        raise FileExistsError(report)
    fitting = True

    def guard(event, params):
        if fitting:
            L.T.C.guard(event, params)
            if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
                p = Path(os.fsdecode(params[0]))
                if p.suffix not in {".py", ".pyc"} and any(
                        s in p.name for s in ("validation", "crossover_", "teacher_frames", "evaluation")):
                    raise PermissionError(p)
        else:
            A.block_private(event, params)

    sys.addaudithook(guard)
    control = L.read(L.OUT / "parity_mps_3.json")
    if (not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
            or control["assets"] != A.sha(L.OUT / "assets.json") or control["core"] != A.sha(Path(M.__file__))
            or control["script"] != A.sha(S.ROOT / "tests/pusht/test_acquisition_local.py")
            or not any(r["variant"] == v and r["device"] == "mps" and r["torch"] == str(torch.__version__)
                       for r in control["checks"])):
        raise RuntimeError("Unverified Mac setup")
    d, terminal, b, base, adapter, _, prior = L.W.restore(S.DATA, v, seed, CPU)
    frozen = [weights(m) for m in (base, adapter)]
    y, train = X.targets(L.ARGS, v, "train", d, CPU)
    paths = (__file__, H.__file__, *H.sources(), M.__file__, L.__file__, L.T.__file__, S.__file__,
             A.DP.__file__, X.P.__file__)
    sig = dict(variant=v, seed=seed, selector=actor, gpu="mps", torch=str(torch.__version__), train=train,
               origin=prior["origin"], frozen=prior["checkpoints"], code={str(Path(p).resolve().relative_to(S.ROOT)): A.sha(Path(p)) for p in paths},
               protocol=A.sha(OUT / "protocol.md"))
    inputs = {k: d[k] for k in H.I.INPUTS}
    print("Computing observed training costs", v, seed, actor)
    observed, obs = X.tables(d, y, b, base, adapter, terminal)
    print("Observed", obs)
    imitation, imit = H.imitate(inputs, b, base, adapter)
    print("Imitation", imit)
    if obs["pairs"] != imit["pairs"] or obs["queries"] != imit["full_reference_calls"]:
        raise ValueError("Mismatched clocks")
    orders = torch.stack([torch.randperm(len(d["q"]), generator=torch.Generator().manual_seed(actor+1000*e))
                          for e in range(A.DP.EPOCHS)])
    torch.manual_seed(actor)
    net = F.R.Scorer()
    start = weights(net)
    data = {k: v.to(GPU) for k, v in inputs.items()}
    costs = dict(zip(ARMS, (observed, imitation)))
    parity = {key: verify(net, inputs, tab) for key, tab in costs.items()}
    print("Verified loss and gradients", parity)
    logs, models = {}, {}
    for key in ARMS:
        if (dest / (key+".json")).exists():
            meta, model = L.restore_arm(dest, key, sig)
        else:
            if (dest / (key+".pt")).exists():
                raise FileExistsError("Orphan checkpoint "+key)
            model = copy.deepcopy(net).to(GPU)
            if weights(model) != start:
                raise ValueError("Mismatched initial weights")
            print("Begin", key)
            graph = M.ExactBatch(data, {k: v.to(GPU) for k, v in costs[key].items()}, True)
            meta = M.refine(model, graph, actor)
            del graph
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("Nonfinite weights")
            meta.update(initial_sha256=start, parameters=A.count(model))
            L.save_arm(dest, key, sig, model, meta)
            meta, model = L.restore_arm(dest, key, sig)
        if meta["initial_sha256"] != start or meta["updates"] != 1350:
            raise ValueError("Unexpected fit")
        logs[key], models[key] = meta, model
    if frozen != [weights(m) for m in (base, adapter)] or any(
            p.requires_grad for m in (base, adapter) for p in m.parameters()):
        raise ValueError("World model changed")
    fit = dict(signature=sig, arms=logs, observed=obs, imitation=imit, order_sha256=X.digest(orders), parity=parity)
    fitting = False
    root = S.DATA / L.T.SOURCE / v
    val = A.load(root / "validation.pt", CPU)
    groups = L.read(root / "groups.json")
    y, dev = X.targets(L.ARGS, v, "validation", val, CPU)
    signed = L.read(OUT.parent / L.W.TRANSFER / v / f"transfer_{seed}.json")
    if signed["fit"] != prior or signed["families"] != groups or signed["validation_sha256"] != dev["input_sha256"]:
        raise ValueError("Changed development set")
    ref, _ = A.terminal_table(val, b, base, adapter)
    table, stats = X.tables(val, y, b, base, adapter, ref.mean(-1))
    scores = {k: X.evaluate(m, val, table) for k, m in models.items()}
    X.write_json(report, dict(fit=fit, families=groups, development=dev, scores=scores, validation_tables=stats))
    print("Complete", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, choices=range(6), required=True)
    args = parser.parse_args()
    with (CACHE.parent / "pusht_mac_gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.task)
