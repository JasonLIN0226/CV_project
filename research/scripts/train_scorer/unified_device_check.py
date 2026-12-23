"""Supplementary check for the one clean PushT fit originally trained on CUDA."""
from argparse import Namespace
import json
import sys

import numpy as np

from scripts.aggregate_results import unified_retention as report
from scripts.train_scorer import unified_retention as base
from scripts.train_scorer.unified_tuned import ROOT


CHECK = ROOT / "clean_cpu_check"
TASK = "pusht/clean"


def fit():
    CHECK.mkdir(parents=True, exist_ok=True)
    protocol = (base.RECORD/"protocol.md").read_bytes()
    (CHECK/"protocol.md").write_bytes(protocol)
    base.RECORD = CHECK
    base.main(Namespace(env="pusht", variant="clean", seed=17, smoke=False, device="cpu"))


def compare():
    lock = json.loads((ROOT/"selection.json").read_text())
    data, refs = {}, {}
    for seed in base.SEEDS:
        meta, data[seed] = report.fit(ROOT, TASK, seed)
        default, refs[seed] = report.fit(CHECK if seed == 17 else base.RECORD, TASK, seed)
        assert meta["config"] == lock["config"] and meta["selection"] == base.digest(ROOT/"selection.json")
        assert default["device"] == meta["device"] == "cpu"
        for field in ("steps", "visits", "decisions", "feature_dim", "actor_seed", "parameters"):
            assert default[field] == meta[field]
        for key in ("unified_retention.py", "sampled_risk.py", "unified_pusht.py"):
            assert default["sources"][key] == meta["sources"][key]
        for field in ("row", "steps", "group"):
            np.testing.assert_array_equal(data[seed][field], refs[seed][field])
    controls = {k: {"CPU default": np.mean([v[k] for v in refs.values()], axis=0)}
                for k in ("risk", "terminal", "early")}
    panel = report.panel(data, np.ones(96, bool), controls)
    lines = ["# Clean PushT with CPU training for all seeds", "",
             "We repeated the original default configuration for seed 17 on CPU. Seeds 29 and 43 were already on CPU. "
             "The tuned fits use the single locked configuration. All scores use the same 32 validation triplets. "
             "The main comparison retains the original GPU run.", "",
             "| Measure | Default | Tuned | Tuned minus default [95% CI] |", "|---|---:|---:|---:|"]
    for k, row in panel["comparisons"].items():
        x = row["CPU default"]
        lines.append(f'| {report.LABELS[k]} | {x["baseline"]:.6f} | {panel["metrics"][k]["mean"]:.6f} | '
                     f'{report.interval(k, x["delta"], True)} |')
    (CHECK/"results.md").write_text("\n".join(lines)+"\n")
    (CHECK/"paired.json").write_text(json.dumps(panel, indent=2, allow_nan=False)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"fit": fit, "compare": compare}[sys.argv[1]]()
