"""Close the same-start REINFORCE control for the mixed-supervised A6 selector."""
import argparse
import sys
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_sampled as S

A, X, F = S.A, S.X, S.F
ARM = "mixed_mixed_sampled"


def sources():
    return [S.__file__, *S.sources()]


def train(refs):
    check = S.exact_check()
    d, seed = refs.d, refs.actor
    device = d["q"].device
    y, source = X.targets(refs.cross, refs.version, "train", d, device)
    if source != refs.original["signature"]["train"]:
        raise ValueError("Changed clock targets")
    costs, obs = X.tables(d, y, refs.b, refs.base, refs.adapter, refs.terminal)
    if any(obs[k] != refs.original["training_tables"][k] for k in ("pairs", "queries")):
        raise ValueError("Different training queries")
    path = refs.prev/"mixed_B0.pt"
    initial = A.sha(path)
    arms = refs.original["arms"]
    if initial != arms["mixed_B0"]["sha256"] or any(
            initial != arms["mixed_mixed_"+k]["initial_sha256"] for k in ("DP", "CE")):
        raise ValueError("Unmatched start")
    order = torch.stack([torch.randperm(len(d["q"]), generator=torch.Generator().manual_seed(seed+1000*e))
                         for e in range(A.DP.EPOCHS)])
    torch.manual_seed(seed)
    net = F.R.Scorer().to(device)
    net.load_state_dict(A.load(path, device))
    info = S.refine(net, {k: d[k] for k in S.H.I.INPUTS}, costs, seed, order)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Nonfinite selector")
    file = refs.folder / (ARM+".pt")
    F.atomic_save(net.state_dict(), file)
    entry = dict(**info, initial_sha256=initial, parameters=A.count(net), sha256=A.sha(file),
                 actual_mac=arms["mixed_mixed_DP"]["actual_mac"])
    return dict(arms={ARM: entry}, observed=obs, order_sha256=X.digest(order), gradient_max_difference=check)


def evaluate(folder, fit, d, costs):
    net = F.R.Scorer()
    net.load_state_dict(A.load(folder / (ARM+".pt"), "cpu"))
    return {ARM: X.evaluate(net.eval().to(d["q"].device), d, costs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--task", type=int, choices=range(6), required=True)
    parser.set_defaults(arm="sampled")
    S.runner.train(parser.parse_args(), sys.modules[__name__])
