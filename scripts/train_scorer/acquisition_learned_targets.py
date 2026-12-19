"""Change B2b's target to the full-prefix forecast with the same DP and warm starts."""
import math
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_pusht_crossover as X
from scripts.train_scorer import acquisition_pusht_imitation as I

A, F = X.A, X.F
STARTS = ("cold", *X.OBJECTIVES)
ARMS = [f"{source}_{objective}_imitate" for source in STARTS for objective in X.OBJECTIVES]
ARMS += ["cold_mixed_DP"]


def sources():
    return [m.__file__ for m in (X, I, X.W, A, X.B, F, F.R)]


@torch.no_grad()
def imitate(d, b, base, adapter):
    q = d["q"]
    start = A.timer(q.device)
    costs = {}
    checks, calls, dense, clamped, worst = 0, 0, 0, 0, 0.
    for t in range(F.FIRST, int(q.max())+1):
        rows = torch.where(q >= t)[0]
        subset = dict(q=torch.full_like(rows, t), p=d["p"][rows, :t+1],
                      actions=d["actions"][rows, :t+max(A.HORIZONS)])
        table, full, stats = I.build(subset, b, base, adapter)
        if t in (F.FIRST, (int(q.max())+F.FIRST)//2, int(q.max())):
            check = I.direct_check(subset, b, base, adapter, table, full)
            checks += check["decoded_pair_calls"]
            worst = max(worst, check["decoded_max"])
        dense += stats["full_reader_calls"]
        calls += stats["adapter_calls"]
        clamped += stats["clamped"]
        values = table.new_zeros((len(q), table.shape[1]))
        values[rows] = table.mean(-1)
        costs[t] = values
    if calls != sum(math.comb(t - A.R + 2, 3)-1 for t in q.tolist()) or dense != int((q-F.FIRST+1).sum()):
        raise ValueError("Incomplete imitation table")
    return costs, dict(pairs=calls, full_reference_calls=dense, pair_checks=dense, extra_pair_checks=checks,
                       extra_reference_checks=checks//5, clamped=clamped, worst_decoded=worst,
                       seconds=A.timer(q.device)-start)


def train(refs):
    d, device = refs.d, refs.d["q"].device
    seed = refs.actor
    projected, metadata = X.targets(refs.cross, refs.version, "train", d, device)
    if metadata != refs.original["signature"]["train"]:
        raise ValueError("Unexpected label provenance")
    observed, stats = X.tables(d, projected, refs.b, refs.base, refs.adapter, refs.terminal)
    imitation, extra = imitate({k: d[k] for k in I.INPUTS}, refs.b, refs.base, refs.adapter)
    if (stats["pairs"] != refs.original["training_tables"]["pairs"] or stats["pairs"] != extra["pairs"]
            or stats["queries"] != extra["full_reference_calls"]):
        raise ValueError("Different training queries")
    print("Matched labels", stats, extra)
    orders = torch.stack([torch.randperm(len(d["q"]), generator=torch.Generator().manual_seed(seed+1000*e))
                          for e in range(A.DP.EPOCHS)])
    logs = {}
    for key in ARMS:
        source, objective, method = key.split("_")
        torch.manual_seed(seed)
        model = F.R.Scorer().to(device)
        if source == "cold":
            initial = X.digest(torch.cat([p.detach().flatten() for p in model.parameters()]))
        else:
            name = source + "_B0"
            src = refs.prev / (name+".pt")
            initial = A.sha(src)
            if (refs.original["arms"][name]["sha256"] != initial or
                    refs.original["arms"][f"{source}_{objective}_DP"]["initial_sha256"] != initial):
                raise ValueError("Changed warm start")
            model.load_state_dict(A.load(src, device))
        data = {k: d[k] for k in I.INPUTS}
        table = imitation if method == "imitate" else observed
        info = X.refine(model, data, table, objective == "mixed", seed)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite fitted selector")
        file = refs.folder / (key+".pt")
        F.atomic_save(model.state_dict(), file)
        logs[key] = dict(**info, initial_sha256=initial, parameters=A.count(model), sha256=A.sha(file),
                         actual_mac=refs.original["arms"]["terminal_terminal_DP"]["actual_mac"])
        print("Completed", key, info["seconds"])
    return dict(arms=logs, observed=stats, imitation=extra, order_sha256=X.digest(orders))


def evaluate(folder, fit, d, costs):
    scores = {}
    for key in ARMS:
        model = F.R.Scorer()
        model.load_state_dict(A.load(folder / (key+".pt"), "cpu"))
        scores[key] = X.evaluate(model.eval().to(d["q"].device), d, costs)
    return scores
