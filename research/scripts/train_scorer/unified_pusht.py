"""PushT with the frozen all-query world model and on-demand memory forecasts.

BM_SCRATCH supplies the original observations and frozen target projections.
PUSHT_ARCHIVE_REPO, PUSHT_WORK_ROOT and PUSHT_QUERY_RUNS point to the original
checkout, checkpoint root and query-shift report's parent directory, respectively.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.prepare_data.acquisition_pusht import split
from scripts.train_scorer import query_shift_common as Q


A = Q.A
FIRST = A.F.FIRST
STUDY = "pusht_query_shift_20261220"
VARIANTS = {"clean": "v5b", "distractors": "v5c", "v5b": "v5b", "v5c": "v5c"}


def _groups(args, version, data, device):
    archive = Q.archive_root(args) / Q.X.T.SOURCE / version
    manifest = Q.read(archive / "inputs.json")
    index = args.work.parent / "pusht" / manifest["source"] / "observation_index.json"
    if A.sha(index) != manifest["index"]:
        raise ValueError("PushT episode manifest changed")
    records = split(Q.read(index)["records"])
    names = []
    for part, d in zip(("train", "validation"), data):
        if d["q"].tolist() != [r["query_frame"] for r in records[part]]:
            raise ValueError(f"Changed PushT {part} episode order")
        names.append([r["family_id"] for r in records[part]])
    if names[1] != Q.read(args.work / Q.X.T.SOURCE / version / "groups.json"):
        raise ValueError("PushT validation families changed")
    ids = {name: i for i, name in enumerate(sorted(set(names[1])) + sorted(set(names[0])))}
    groups = torch.tensor([ids[name] for part in names for name in part], dtype=torch.long)
    if (len(ids) != 992 or len(set(names[1])) != 32 or
            groups.bincount().ne(3).any() or len(names[0]) != 2880 or len(names[1]) != 96):
        raise ValueError("Expected 960 training and 32 validation triplets")
    return groups.to(device)


class PushT:
    budget = 2

    def __init__(self, args, version, seed, checkpoint, receipt, device):
        if ((receipt["version"], receipt["seed"], receipt["condition"]) != (version, seed, "balanced")
                or A.sha(checkpoint) != receipt["sha256"]):
            raise ValueError("Changed PushT all-query checkpoint")
        self.world_sha256 = receipt["sha256"]
        weights = A.load(checkpoint, device)
        with torch.random.fork_rng(devices=[]):
            self.recent = Q.frozen(weights, "recent", device)
            self.adapter = Q.frozen(weights, "full", device)

        parts = [Q.inputs(args, part, device) for part in ("train", "validation")]
        data, targets, bases = zip(*parts)
        self.groups = _groups(args, version, data, device)
        self.train_ids = torch.arange(len(data[0]["q"]), device=device)
        self.eval_ids = torch.arange(len(self.train_ids), len(self.groups), device=device)
        self.steps = torch.cat([d["q"] for d in data]).long() - FIRST + 1
        if FIRST != self.budget + A.R or self.steps.min() < 2 or tuple(A.HORIZONS) != (6, 12):
            raise ValueError("Unexpected PushT decision clocks or forecast horizons")
        self.inputs = {k: torch.cat([d[k] for d in data]) for k in ("p", "actions")}
        self.targets = {k: torch.cat([y[k] for y in targets]) for k in ("y", "squared")}
        self.basis = bases[0]

    def weights(self, steps):
        clocks = torch.arange(FIRST, FIRST + steps, device=self.steps.device)
        return Q.X.B.weights(torch.full_like(clocks, FIRST + steps - 1), clocks, mixed=True)

    def features(self, rows, clock, pool):
        # At the first overflow frame 6 is current and frames 3 through 6 are recent.
        return A.features(self.inputs, rows, clock + FIRST, pool)

    @torch.no_grad()
    def _errors(self, rows, clock, kept):
        # Share the recent-only computation within each (episode, query) bucket.
        width = self.inputs["p"].shape[1]
        keys, lookup = torch.unique(rows * width + clock + FIRST, return_inverse=True)
        ctx = A.context(self.inputs, keys // width, keys % width)
        base = torch.cat([self.recent(x) for x in ctx.split(4096)])
        result = []
        for ix, pair in zip(lookup.split(4096), kept.split(4096)):
            ids, t = keys[ix] // width, keys[ix] % width
            mask = torch.ones_like(pair, dtype=torch.bool)
            slots = A.slots(self.inputs, ids, t, pair, mask)
            prediction = base[ix] + self.adapter(ctx[ix], slots, mask)
            result.append(A.mse(prediction, self.targets["y"][ids, t],
                                self.targets["squared"][ids, t], self.basis))
        return torch.cat(result)

    def cost(self, rows, clock, kept):
        return self._errors(rows, clock, kept).mean(-1)

    def metrics(self, rows, clock, kept):
        six, twelve = self._errors(rows, clock, kept).unbind(-1)
        return {"terminal_6": six, "terminal_12": twelve, "terminal": (six + twelve) / 2}


def load(variant: str, seed: int, device: torch.device) -> PushT:
    version = VARIANTS[variant]
    work = Path(os.environ["BM_SCRATCH"]) / "reproduction"
    repo = Path(os.environ.get("PUSHT_ARCHIVE_REPO", Path(__file__).resolve().parents[2]))
    args = SimpleNamespace(work=work, out=repo / "runs" / STUDY,
                           task=Q.TASKS.index((version, seed)), condition="balanced")
    trained = Path(os.environ.get("PUSHT_WORK_ROOT", Path.home() / "cv-query-weights-20261220"))
    reports = Path(os.environ.get("PUSHT_QUERY_RUNS", Path.home() / "cv-query-shift-20261220" / "runs"))
    suffix = Path(STUDY) / version / str(seed) / args.condition
    checkpoint = trained / suffix / "reader.pt"
    receipt = Q.read(reports / suffix / "world.json")
    return PushT(args, version, seed, checkpoint, receipt, device)
