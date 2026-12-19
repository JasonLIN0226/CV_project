"""Cold mixed A6 score-function training on Apple MPS, distractor histories only."""
import argparse
import copy
import fcntl
import math
import os
from pathlib import Path
import sys

import torch

from scripts.train_scorer import acquisition_learned_mac as T
from scripts.train_scorer import acquisition_sampled as P
from scripts.train_scorer import optimization_pusht_compute as compute
from scripts.train_scorer import optimization_pusht_continue as continued

A, F, X, M, L, S = T.A, T.F, T.X, T.M, T.L, T.S
CPU, GPU = T.CPU, T.GPU
NAME = "acquisition_sampled_mac_20261213"
OUT, CACHE = S.ROOT/"runs"/NAME, S.ROOT/"build"/NAME
VERSION, ORDER = "v5c", [29, 43, 17]
ARM = "cold_mixed_sampled"
ARMS = (ARM,)
PATHS = P.PATHS


def sources():
    paths = (__file__, T.__file__, P.__file__, *P.sources(), M.__file__, L.__file__, S.__file__,
             compute.__file__, continued.__file__)
    return {str(Path(p).resolve().relative_to(S.ROOT)): A.sha(Path(p)) for p in paths}


def training_guard(event, params):
    L.T.C.guard(event, params)
    if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(params[0]))
        if p.suffix not in {".py", ".pyc"} and any(
                key in p.name for key in ("validation", "crossover_", "teacher_frames", "evaluation",
                                          "sampled_", "targets_", "transfer_", "summary_", "identity_")):
            raise PermissionError(p)


class SampledBatch(M.ExactBatch):
    def __init__(self, data, costs, actor):
        if set(data) != T.H.I.INPUTS or PATHS != 16:
            raise ValueError("Expected causal policy inputs and 16 paths")
        super().__init__(data, costs, True)
        self.generator = torch.Generator(device="cpu").manual_seed(actor+51000)
        self.branches = [b.reshape(-1, 3) for b in self.branch]
        self.updates = 0

    def estimate(self, model, rows, tape):
        if tape.shape != (len(self.sizes), len(rows), PATHS):
            raise ValueError("Unexpected tape dimensions")
        logits = self.logits(model, self.features(rows)).split(self.sizes, 1)
        costs = self.current.index_select(0, rows).split(self.cols, 1)
        return P.estimate(zip(logits, self.branches, costs), tape)

    def loss(self, model, rows, tape=None):
        if tape is None:
            tape = torch.rand(len(self.sizes), len(rows), PATHS, generator=self.generator, device=CPU).to(rows.device)
            self.updates += 1
        obj, risk, _ = self.estimate(model, rows, tape)
        return risk.mean(1).detach() + (obj-obj.detach())


def batch(d, costs, actor, device):
    return SampledBatch({k: v.to(device) for k, v in d.items()},
                        {k: v.to(device) for k, v in costs.items()}, actor)


def verify(net, d, costs, actor, rows=(0, 1439, 2879), device=GPU):
    selected = torch.tensor(rows)
    sub = {k: v[selected] for k, v in d.items()}
    table = {k: v[selected] for k, v in costs.items()}
    ids = torch.arange(len(rows))
    ref, local = copy.deepcopy(net), copy.deepcopy(net).to(device)
    graph = batch(sub, table, actor, device)
    tape = torch.rand(len(table), len(rows), PATHS, generator=torch.Generator().manual_seed(130010))
    obj, risk, logs = P.surrogate(ref, sub, table, ids, tape)
    obj.mean().backward()
    with torch.no_grad():
        _, sampled, track = graph.estimate(local, ids.to(device), tape.to(device))
        torch.testing.assert_close(sampled.cpu(), risk, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(track.cpu(), logs, atol=2e-5, rtol=1e-5)
    loss = graph.loss(local, ids.to(device), tape.to(device))
    torch.testing.assert_close(loss.detach().cpu(), risk.mean(1), atol=1e-5, rtol=1e-5)
    loss.mean().backward()
    peak = 0.
    for a, b in zip(ref.parameters(), local.parameters()):
        torch.testing.assert_close(a.grad, b.grad.cpu(), atol=2e-5, rtol=1e-4)
        peak = max(peak, float((a.grad-b.grad.cpu()).abs().max()))
    return dict(rows=list(rows), gradient=peak, loss=float((loss.detach().cpu()-risk.mean(1)).abs().max()),
                path_error=float((sampled.cpu()-risk).abs().max()), tape_sha256=X.digest(tape))


def synthetic(device=GPU):
    gen = torch.Generator().manual_seed(2714)
    d = dict(q=torch.tensor([7, 9, 11]), p=torch.randn(3, 12, A.RANK, generator=gen),
             actions=torch.randn(3, 23, 2, generator=gen))
    costs = {t: torch.rand(3, math.comb(t-A.R+1, 2), generator=gen) for t in range(F.FIRST, 12)}
    torch.random.default_generator.manual_seed(127)
    return verify(F.R.Scorer(), d, costs, 127, (0, 1, 2), device)


def check_setup():
    if not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Apple MPS required with unsupported operation fallback disabled")
    control = L.read(L.OUT/"parity_mps_3.json")
    if (control["assets"] != A.sha(L.OUT/"assets.json") or control["core"] != A.sha(Path(M.__file__))
            or control["script"] != A.sha(S.ROOT/"tests/pusht/test_acquisition_local.py")
            or not any(r["variant"] == VERSION and r["device"] == "mps" and r["torch"] == str(torch.__version__)
                       for r in control["checks"])):
        raise RuntimeError("Unverified Mac setup")


def fit_arm(dest, sig, net, inputs, costs):
    actor, start = sig["selector"], T.weights(net)
    teacher = dict(train=len(inputs["q"]), scored_training_pools=0, scored_prefix_pools=0)
    expected = dict(initial_sha256=start, parameters=A.count(net), paths=PATHS, uniform_seed=actor+51000,
                    sampled_paths=1350*A.BATCH*PATHS, actual_mac=X.budget(teacher, max(costs))["target_mac"])
    if not (dest/(ARM+".json")).exists():
        if (dest/(ARM+".pt")).exists():
            raise FileExistsError("Orphan checkpoint "+ARM)
        model = copy.deepcopy(net).to(GPU)
        if T.weights(model) != start:
            raise ValueError("Mismatched initial weights")
        print("Begin", ARM, "with the common optimizer loop")
        graph = batch(inputs, costs, actor, GPU)
        meta = M.refine(model, graph, actor)
        if graph.updates != meta["updates"] or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Unexpected training state")
        L.save_arm(dest, ARM, sig, model, dict(**meta, **expected))
    entry, saved = L.restore_arm(dest, ARM, sig)
    if (any(entry[k] != v for k, v in expected.items()) or entry["updates"] != 1350
            or len(entry["mse"]) != 30 or not all(math.isfinite(y) for y in entry["mse"])
            or not all(torch.isfinite(p).all() for p in saved.parameters())):
        raise ValueError("Unexpected sampled fit")
    return entry, saved


def run(seed):
    fitting = True

    def guard(event, params):
        (training_guard if fitting else A.block_private)(event, params)

    sys.addaudithook(guard)
    check_setup()
    analytical = P.exact_check()
    print("CPU integrated gradient maximum error", analytical)
    if seed is None:
        print("MPS synthetic parity", synthetic())
        return
    v, actor = VERSION, A.SEEDS[seed]
    dest = CACHE/v/f"reader_{seed}"
    report = OUT/v/f"sampled_{seed}.json"
    if report.exists():
        raise FileExistsError(report)
    if not all((OUT/v/f"sampled_{s}.json").is_file() for s in ORDER[:ORDER.index(seed)]):
        raise ValueError("Require prior completed seeds in order 29, 43, 17")
    dest.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    d, terminal, b, base, adapter, _, prior = L.W.restore(S.DATA, v, seed, CPU)
    frozen = [T.weights(m) for m in (base, adapter)]
    y, train = X.targets(L.ARGS, v, "train", d, CPU)
    sig = dict(variant=v, seed=seed, selector=actor, gpu="mps", torch=str(torch.__version__), train=train,
               origin=prior["origin"], frozen=prior["checkpoints"], code=sources(), protocol=A.sha(OUT/"protocol.md"))
    inputs = {k: d[k] for k in T.H.I.INPUTS}
    print("Computing observed training costs", v, seed, actor)
    costs, obs = X.tables(d, y, b, base, adapter, terminal)
    if obs["queries"] != train["queries"]:
        raise ValueError("Mismatched clocks")
    print("Observed", obs)
    orders = torch.stack([torch.randperm(len(d["q"]), generator=torch.Generator().manual_seed(actor+1000*e))
                          for e in range(A.DP.EPOCHS)])
    torch.manual_seed(actor)
    net = F.R.Scorer()
    parity = verify(net, inputs, costs, actor)
    print("Verified sampled losses and gradients", parity)
    entry, saved = fit_arm(dest, sig, net, inputs, costs)
    if frozen != [T.weights(m) for m in (base, adapter)] or any(
            p.requires_grad for m in (base, adapter) for p in m.parameters()):
        raise ValueError("World model changed")
    fit = dict(signature=sig, arms={ARM: entry}, observed=obs, order_sha256=X.digest(orders),
               gradient_max_difference=analytical, parity={ARM: parity})
    fitting = False
    root = S.DATA/L.T.SOURCE/v
    val = A.load(root/"validation.pt", CPU)
    groups = L.read(root/"groups.json")
    y, dev = X.targets(L.ARGS, v, "validation", val, CPU)
    signed = L.read(OUT.parent/L.W.TRANSFER/v/f"transfer_{seed}.json")
    if signed["fit"] != prior or signed["families"] != groups or signed["validation_sha256"] != dev["input_sha256"]:
        raise ValueError("Changed development set")
    ref, _ = A.terminal_table(val, b, base, adapter)
    table, stats = X.tables(val, y, b, base, adapter, ref.mean(-1))
    scores = {ARM: X.evaluate(saved, val, table)}
    X.write_json(report, dict(fit=fit, families=groups, development=dev, scores=scores, validation_tables=stats))
    print("Complete", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=ORDER)
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    with (CACHE.parent/"pusht_mac_gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.seed)
