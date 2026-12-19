"""Immutable lineage and approval checks for the narrow, single-question PushT replay."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

from scripts.train_scorer.optimization_pusht_warm import write_json

STUDY = "acquisition_content_replication_20261212"
REHEARSAL = "acquisition_content_dev_20261212"
ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "src/bounded_memory/environments/pusht"
FILES = [
    "scripts/evaluate/acquisition_content_control.py", "torch/acquisition_content_replication.sbatch",
    "scripts/prepare_data/acquisition_content_replication.py", "scripts/encode/acquisition_content_replication.py",
    "scripts/evaluate/acquisition_content_replication.py", "scripts/evaluate/acquisition_pusht_content.py",
    "scripts/aggregate_results/acquisition_pusht.py", "scripts/train_scorer/optimization_pusht_warm.py",
    "scripts/train_scorer/acquisition_pusht.py", "scripts/train_scorer/pusht_feedback.py",
    "scripts/prepare_data/acquisition_pusht.py", "src/bounded_memory/predictors/phase1/encoders.py",
    "src/bounded_memory/predictors/phase1/utils.py",
    *["src/bounded_memory/environments/pusht/"+name+".py" for name in (
        "prepare_pusht_cog_marker_v5c_data", "pusht_cog_marker_v5c", "prepare_pusht_cog_v4_data",
        "pusht_cog_cue", "pusht_cog_coherent", "pusht_cog_natural", "pusht_cog_matched", "pusht",
        "probe_pusht_cog_features", "retention_pusht_cog", "train_pusht_cog_predictor", "corpora")],
    f"runs/{REHEARSAL}/design.json", f"runs/{REHEARSAL}/protocol.md", f"runs/{REHEARSAL}/development.json",
    f"runs/{STUDY}/plan.md",
]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, value):
    if sha(path) != value:
        raise ValueError(f"Digest mismatch at {path}")


def packages(names):
    return {k: importlib.metadata.version(k) for k in names}


def read(path):
    return json.loads(path.read_text())


def forbid(event, params):
    if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(params[0]))
        if ("evaluation_only" in p.parts or "evaluation" in p.parts or p.name == "observation_index.json"
                or p.name.startswith("cog_evaluation")):
            raise PermissionError("Reserved data are inaccessible")


class Study:
    def __init__(self, step):
        sys.addaudithook(forbid)
        parser = argparse.ArgumentParser()
        parser.add_argument("--mode", choices=["validation", "replication"], required=True)
        parser.add_argument("--scratch", type=Path, required=True)
        args = parser.parse_args()
        self.mode = args.mode
        self.dev = self.mode == "validation"
        self.scratch = args.scratch
        self.work = self.scratch / "reproduction"
        self.home = ROOT / "runs" / STUDY
        self.original = ROOT / "runs" / REHEARSAL
        self.staged = self.work / STUDY / self.mode
        self.out = self.home / self.mode
        self.step = step
        self.cfg = read(self.original / "design.json")
        self.lock = None
        if not self.dev:
            lock = self.home / "candidate.json"
            auth = read(self.home / "approval.json")
            if auth.get("decision") != "approve_single_fresh_v5c_run":
                raise PermissionError("No approved lock")
            verify(lock, auth["manifest_sha256"])
            self.lock = read(lock)
            if set(self.lock["sources"]) != set(FILES) or not self.lock["replay_passed"]:
                raise PermissionError("Missing source or development replay")
            for name, digest in self.lock["sources"].items():
                verify(ROOT / name, digest)
            for name, digest in self.lock["evidence"].items():
                verify(self.home / name, digest)
            for name, digest in self.lock["weights"].items():
                verify(self.work / name, digest)
            if self.cfg != self.lock["design"]:
                raise ValueError("Changed prespecified study")
        if (self.cfg["variant"] != "v5c" or self.cfg["families"] != 32 or self.cfg["siblings"] != 3
                or self.cfg["proposed_fresh_block"] != dict(start=2026960000, candidates=999, accepted_families=32, enabled=False)):
            raise ValueError("Unexpected design")
        self.out.mkdir(parents=True, exist_ok=True)
        self.staged.mkdir(parents=True, exist_ok=True)
        self.receipt = self.out / (step+".json")
        if self.receipt.exists():
            raise FileExistsError(self.receipt)
        self.signature = dict(mode=self.mode, design=sha(self.original / "design.json"), control=sha(Path(__file__)),
                              script=sha(Path(sys.argv[0])), launcher=sha(ROOT / "torch/acquisition_content_replication.sbatch"),
                              manifest=sha(self.home / "candidate.json") if not self.dev else None)

    def runtime(self, fields):
        if self.lock is not None and self.lock["runtime"][self.step] != fields:
            raise ValueError("Runtime or dependency mismatch")
        self.signature["runtime"] = fields

    def previous(self, step):
        old = read(self.out / (step+".json"))
        for key in ("mode", "design", "control", "launcher", "manifest"):
            if old["signature"][key] != self.signature[key]:
                raise ValueError("Pipeline lineage mismatch")
        if old["stage"] != step or old["complete"] is not True:
            raise ValueError("Bad predecessor")
        for file, digest in old["files"].items():
            verify(self.staged / file, digest)
        return old

    def save(self, details, files):
        log = dict(stage=self.step, complete=True, job=os.environ["SLURM_JOB_ID"],
                   signature=self.signature, details=details, files={k: sha(self.staged / k) for k in files})
        write_json(self.receipt, log)
        print("Verified", self.step, self.mode, self.receipt, flush=True)
