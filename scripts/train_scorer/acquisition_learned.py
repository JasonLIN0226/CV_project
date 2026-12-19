"""Train one matched A6 baseline cell and freeze it before any development access."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from scripts.train_scorer import acquisition_pusht_crossover as X

A, F = X.A, X.F
CROSS = "acquisition_crossover_20261212"


def identity(prior, meta, version, seed, device):
    sig = meta["signature"]
    if (sig["variant"], sig["seed"], sig["selector"]) != (version, seed, A.SEEDS[seed]):
        raise ValueError("Unexpected seed pairing")
    if (sig["origin"] != prior["origin"] or sig["frozen"] != prior["checkpoints"]
            or sig["train"]["input_sha256"] != prior["train_sha256"]
            or sig["train"]["basis_sha256"] != prior["bases_sha256"]):
        raise ValueError("World model or preprocessing mismatch")
    for module in X, X.W, X.T, A, X.B, F, F.R:
        src = Path(module.__file__)
        if sig["code"][src.name] != A.sha(src):
            raise ValueError(f"Changed B2b code {src}")
    if str(torch.__version__) != sig["torch"]:
        raise ValueError("Unexpected PyTorch version")
    if device.type == "cuda" and ("H200" not in sig["gpu"] or torch.cuda.get_device_name() != sig["gpu"]):
        raise ValueError("Different GPU than the B2b control")


def train(args, driver):
    fitting = True
    source_files = [Path(i).resolve() for i in (__file__, driver.__file__, *driver.sources())]
    source_hashes = {str(path.relative_to(Path(__file__).resolve().parents[2])): A.sha(path)
                     for path in source_files}

    def guard(event, params):
        if fitting:
            X.T.C.guard(event, params)
            if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(params[0]))
                if (path.suffix not in {".py", ".pyc"} and
                        ("validation" in path.name or "crossover_" in path.name or
                         (args.arm != "pafu" and "teacher_frames" in path.name))):
                    raise PermissionError(f"Forbidden during training {path.name}")
        else:
            A.block_private(event, params)

    sys.addaudithook(guard)
    v, seed = X.W.TASKS[args.task]
    actor = A.SEEDS[seed]
    device = torch.device("cpu" if args.arm == "pafu" else "cuda")
    root = args.work / X.T.SOURCE / v
    folder = args.work / args.out.name / v / f"reader_{seed}" / args.arm
    prev = args.work / CROSS / v / f"reader_{seed}"
    dest = args.out / v / f"{args.arm}_{seed}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    cross = SimpleNamespace(work=args.work, out=args.out.parent / CROSS)
    with (folder / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            raise FileExistsError(dest)
        original = json.loads((prev / "fit.json").read_text())
        d, terminal, b, base, adapter, _, prior = X.W.restore(args.work, v, seed, device)
        identity(prior, original, v, seed, device)
        frozen = [p.clone() for m in (base, adapter) for p in m.parameters()]
        signature = dict(version=v, seed=seed, selector=actor, arm=args.arm, torch=str(torch.__version__),
                         device="cpu" if device.type == "cpu" else torch.cuda.get_device_name(),
                         code=source_hashes,
                         protocol=A.sha(args.out / "protocol.md"), crossover=A.sha(prev / "fit.json"),
                         world=prior["origin"], train=prior["train_sha256"], basis=prior["bases_sha256"])
        stamp = folder / "fit.json"
        refs = SimpleNamespace(d=d, terminal=terminal, b=b, base=base, adapter=adapter, actor=actor,
                               prev=prev, original=original, version=v, cross=cross, folder=folder,
                               args=args, signature=signature)
        if stamp.exists():
            fit = json.loads(stamp.read_text())
            if fit["signature"] != signature:
                raise ValueError("Changed fit signature")
        else:
            details = driver.train(refs)
            if any(x.requires_grad or not torch.equal(x, y) for x, y in zip(
                    [p for m in (base, adapter) for p in m.parameters()], frozen)):
                raise ValueError("Changed frozen world model")
            fit = dict(signature=signature, job=os.environ["SLURM_JOB_ID"], **details)
            X.write_json(stamp, fit)
        del refs, d, terminal
        for key, info in fit["arms"].items():
            if A.sha(folder / (key+".pt")) != info["sha256"]:
                raise ValueError("Changed selector checkpoint")
        fitting = False
        val = A.load(root / "validation.pt", device)
        families = json.loads((root / "groups.json").read_text())
        y, receipt = X.targets(cross, v, "validation", val, device)
        paired = json.loads((cross.out / v / f"crossover_{seed}.json").read_text())
        if (paired["fit"] != original or paired["families"] != families or
                paired["development"] != receipt or len(families) != 96):
            raise ValueError("Changed original comparison")
        last, calls = A.terminal_table(val, b, base, adapter)
        X.T.verify(val, b, base, adapter, last, calls)
        costs, stats = X.tables(val, y, b, base, adapter, last.mean(-1))
        if stats["pairs"] != paired["validation_tables"]["pairs"]:
            raise ValueError("Development table size mismatch")
        r = torch.arange(len(families), device=device)
        for row in paired["scores"].values():
            i, j = torch.tensor(row["kept"], device=device).T
            torch.testing.assert_close(last[r, F.pair_id(i, j)].mean(-1),
                                       torch.tensor(row["terminal"], device=device), atol=5e-5, rtol=1e-5)
        scores = driver.evaluate(folder, fit, val, costs)
        if scores.keys() != fit["arms"].keys():
            raise ValueError("Missing dev scores")
        X.write_json(dest, dict(fit=fit, families=families, development=receipt, scores=scores,
                                validation_tables=stats, evaluation_job=os.environ["SLURM_JOB_ID"]))
        print("Completed", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--task", type=int, choices=range(6), required=True)
    parser.add_argument("--arm", choices=("pafu", "targets"), required=True)
    args = parser.parse_args()
    if args.arm == "pafu":
        from scripts.train_scorer import acquisition_learned_pafu as driver
    else:
        from scripts.train_scorer import acquisition_learned_targets as driver
    train(args, driver)
