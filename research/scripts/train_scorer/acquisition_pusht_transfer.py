"""Transfer the frozen full-history reader to a two-slot exact-DP selector."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_pusht as A
from scripts.train_scorer import acquisition_pusht_extra as E
from scripts.train_scorer import acquisition_pusht_rounds as C

SOURCE = "acquisition_pusht_20261212"
CLOCKS = ("terminal", "control")


def restore(root, seed, device):
    path = root / f"reader_{seed}"
    fit = json.loads((path / "fit.json").read_text())
    if fit["source_sha256"] != A.sha(Path(A.__file__)) or fit["seed"] != seed or fit["A4"]["seed"] != A.SEEDS[seed]:
        raise ValueError("Original code or seeds changed")
    if fit["inputs"] != A.sha(root / "train.pt") or fit["bases"] != A.sha(root / "bases.pt"):
        raise ValueError("Training artifacts changed")
    for file, digest in fit["checkpoint_sha256"].items():
        if A.sha(path / file) != digest:
            raise ValueError(f"Input changed {file}")
    weights = A.load(path / "reader.pt", device)
    base, reader = A.Reader(), A.Reader(True)
    base.load_state_dict(weights["recent"])
    reader.load_state_dict(weights["full"])
    return [m.to(device).eval().requires_grad_(False) for m in (base, reader)], fit


@torch.no_grad()
def verify(d, b, base, reader, table, calls):
    q = d["q"]
    if not torch.isfinite(table).all() or calls != sum(math.comb(t - A.R + 1, 2) for t in q.tolist()):
        raise ValueError("Missing or invalid pair costs")
    rows = torch.arange(len(q), device=q.device)
    idx, valid = A.slot_indices(q, "fifo")
    ctx = A.context(d, rows, q)
    coeff = base(ctx) + reader(ctx, A.slots(d, rows, q, idx, valid), valid)
    direct = A.mse(coeff, d["y"], d["squared"], b)
    matched = table[rows, A.F.pair_id(idx[:, 0], idx[:, 1])]
    torch.testing.assert_close(matched, direct, atol=5e-5, rtol=0.)
    return float((matched - direct).abs().max())


def check(work):
    import unittest
    from scripts.train_scorer.acquisition_pusht_test import InputTests
    from scripts.train_scorer.acquisition_pusht_rounds_test import RoundTests
    sys.addaudithook(C.guard)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (InputTests, RoundTests))
    test = unittest.TextTestRunner(verbosity=2).run(suite)
    if not test.wasSuccessful():
        raise RuntimeError("DP or decoding tests failed")
    for variant in ("v5b", "v5c"):
        root = work / variant
        b = A.load(root / "bases.pt", "cpu")
        d = {k: v[:4] for k, v in A.read_train(root / "train.pt", "cpu").items()}
        for seed in A.SEEDS:
            (base, reader), _ = restore(root, seed, "cpu")
            if any(p.requires_grad for m in (base, reader) for p in m.parameters()):
                raise ValueError("Training a frozen reader")
            values, calls = A.terminal_table(d, b, base, reader)
            verify(d, b, base, reader, values, calls)
            torch.testing.assert_close(values, E.table(d, b, base, reader), atol=5e-5, rtol=0.)
            print("Verified two-slot readout", variant, seed)
    print("All preflight checks passed")


@torch.no_grad()
def augment(result, clock, d, b, base, reader, groups, reference):
    origin = reference[clock]
    t = d["q"] - (20 if clock == "control" else 0)
    if origin["clocks"] != t.tolist() or origin["donors"] != A.donors(groups, t).tolist():
        raise ValueError("Development clock or swap mapping changed")
    rows = torch.arange(len(t), device=t.device)
    ctx = A.context(d, rows, t)
    recent = base(ctx)
    y = d["target_control" if clock == "control" else "target"]
    donors = A.donors(groups, t)
    for key in ("common", "own", "fifo", "spread", "first", "diversity"):
        idx = torch.tensor(result["kept"][key], device=t.device)
        if not ((idx[:, 0] < idx[:, 1]) & (idx[:, 0] >= 0) & (idx[:, 1] <= t-A.R)).all():
            raise ValueError("Illegal deployment selection")
        valid = torch.ones_like(idx, dtype=torch.bool)
        pred = recent + reader(ctx, A.slots(d, donors, t, idx, valid), valid)
        diff = pred @ b["basis"].T + b["offset"] - y
        for name, value in (("mse", diff), ("raw_mse", diff*b["std"])):
            result[name][key+"_swap"] = value.square().mean(-1).tolist()
    for metric in ("mse", "raw_mse"):
        scores = result[metric]
        for k in ("A0", "A-empty", "A4", "A6"):
            scores[k] = origin[metric][k]
        if result["kept"]["common"] != origin["kept"]["A4"]:
            raise ValueError("Archived common paths changed")
        torch.testing.assert_close(torch.tensor(scores.pop("swap")), torch.tensor(scores["own_swap"]),
                                   atol=5e-5, rtol=0.)
    result["clocks"], result["donors"] = origin["clocks"], origin["donors"]


def run(args):
    fitting = True

    def guard(event, params):
        if fitting:
            C.guard(event, params)
        else:
            A.block_private(event, params)
    sys.addaudithook(guard)
    device = torch.device("cuda")
    root = args.work / args.version
    dest = args.save / args.version / f"reader_{args.seed}"
    out = args.out / args.version / f"transfer_{args.seed}.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    dest.mkdir(exist_ok=True, parents=True)
    if out.exists() or (dest / "fit.json").exists():
        raise FileExistsError("Preserve completed fit")
    (base, reader), origin = restore(root, args.seed, device)
    frozen = [p.clone() for m in (base, reader) for p in m.parameters()]
    b = A.load(root / "bases.pt", device)
    d = A.read_train(root / "train.pt", device)
    start = A.timer(device)
    table, calls = A.terminal_table(d, b, base, reader)
    seconds = A.timer(device) - start
    mismatch = verify(d, b, base, reader, table, calls)
    A.F.atomic_save(table, dest / "terminal.pt")
    actor, metrics = A.train_selector(d, table.mean(-1), A.SEEDS[args.seed])
    for k in ("seed", "updates", "trainable", "epochs", "states_per_epoch"):
        if metrics[k] != origin["A4"][k]:
            raise ValueError(f"A4 training budget differs for {k}")
    trained = [p for m in (base, reader) for p in m.parameters()]
    if any(p.requires_grad or not torch.equal(p, prev) for p, prev in zip(trained, frozen)):
        raise ValueError("Reader weights changed")
    A.F.atomic_save(actor.state_dict(), dest / "selector.pt")
    fit = dict(job=os.environ.get("SLURM_JOB_ID"), seed=args.seed, selector=metrics,
               version=args.version, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               train_sha256=origin["inputs"], bases_sha256=origin["bases"], origin=origin["checkpoint_sha256"],
               source=A.sha(Path(__file__)), core=A.sha(Path(A.__file__)), readout=A.sha(Path(E.__file__)),
               costs=dict(seconds=seconds, reader_calls=len(d["q"]), adapter_calls=calls, check_error=mismatch),
               checkpoints={k: A.sha(dest / k) for k in ("terminal.pt", "selector.pt")})
    (dest / "fit.json").write_text(json.dumps(fit, allow_nan=False, indent=2)+"\n")
    del table, d
    fitting = False
    folder = args.out.parent / SOURCE / args.version
    reference = json.loads((folder / f"reader_{args.seed}.json").read_text())
    groups = json.loads((root / "groups.json").read_text())
    digest = json.loads((folder / "inputs.json").read_text())["validation"]["sha256"]
    if A.sha(root / "validation.pt") != digest or reference["families"] != groups:
        raise ValueError("Changed development inputs")
    if reference["train"]["checkpoint_sha256"] != fit["origin"]:
        raise ValueError("Mismatched A4 reference")
    val = A.load(root / "validation.pt", device)
    result = dict(fit=fit, families=groups, validation_sha256=digest)
    for clock in CLOCKS:
        fixed = reference[clock]["kept"]["A4"]
        item = E.evaluate(val, b, (base, reader, None, actor), fixed, groups, clock == "control")
        augment(item, clock, val, b, base, reader, groups, reference)
        result[clock] = item
        print(clock, item["max_decode_error"])
    out.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False) + "\n")
    out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, choices=list(A.SEEDS))
    parser.add_argument("--version", choices=["v5b", "v5c"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.work)
    else:
        run(args)
