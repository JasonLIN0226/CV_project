"""Run against the snapshot repository root to regenerate the two archived panels."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

SEEDS = [17, 29, 43]
MODELS = ["multihead", "item_attention"]


def gate_rows(root, files, reference):
    grouped = defaultdict(dict)
    sources = sorted((root / "results/memory_baselines/gate_team").glob("rows_seed*.json"))
    sources += sorted(
        (root / "runs/motion_v2_baselines_20261204/gate").glob("weaver_sparse_seed*.json")
    )
    for file in sources:
        files.append(file)
        for row in json.loads(file.read_text())["rows"]:
            rows = grouped[row["policy"], row["seed"]]
            key = row["pair"], row["episode"], row["horizon"]
            if key in rows:
                raise ValueError(f"Duplicate Gate outcome at {key}")
            rows[key] = row
    methods = sorted([*reference, "weaver_sparse"])
    cohort = sorted(grouped[methods[0], SEEDS[0]])
    episodes = sorted({(pair, episode) for pair, episode, _ in cohort})
    if (
        len(episodes) != 192
        or len({e for _, e in episodes}) != 192
        or cohort != [(p, e, h) for p, e in episodes for h in (3, 6)]
    ):
        raise ValueError("Wrong validation episodes or horizons")
    shape = (len(methods), 3, 192, 2)
    y = np.empty(shape, np.uint8)
    mse = np.empty(shape, np.float32)
    cues = np.empty(shape, np.int8)
    for m, method in enumerate(methods):
        for j, seed in enumerate(SEEDS):
            records = grouped[method, seed]
            if sorted(records) != cohort:
                raise ValueError(f"Unpaired Gate rows for {method}/{seed}")
            for i, key in enumerate(cohort):
                row = records[key]
                pos = (m, j, i // 2, i % 2)
                y[pos] = row["route_accuracy"]
                mse[pos] = row["normalized_mse"]
                cues[pos] = -1 if row["cue_kept"] is None else row["cue_kept"]
                if y[pos] != row["route_accuracy"] or float(mse[pos]) != row["normalized_mse"]:
                    raise ValueError("Lossy Gate conversion")
    pairs = np.unique([p for p, _ in episodes], return_inverse=True)[1]
    return dict(
        gate_methods=methods,
        gate_routes=y,
        gate_mse=mse,
        gate_cues=cues,
        gate_pairs=pairs.astype("uint8"),
    )


def synergy_rows(root, files, reference):
    methods = sorted(reference[MODELS[0]]["policies"])
    shape = (2, len(methods), 3, 3)
    regret = np.full(shape, np.nan)
    lost = np.full(shape, np.nan)
    for m, model in enumerate(MODELS):
        rows = defaultdict(dict)
        paths = sorted((root / "runs/repro_20261111/synergy/replay").glob(f"*_{model}_seed*.json"))
        for path in paths:
            files.append(path)
            doc = json.loads(path.read_text())
            if doc["reader"] != model or doc["records"] != 3456:
                raise ValueError(f"Wrong cohort in {path}")
            for method, row in doc["policies"].items():
                if method not in methods:
                    continue
                seed = row["seed"]
                if (
                    seed not in (None, doc["seed"])
                    or seed in rows[method]
                    and rows[method][seed] != row["metrics"]
                ):
                    raise ValueError(f"Conflicting seed in {path}")
                rows[method][seed] = row["metrics"]
        for j, method in enumerate(methods):
            subset = rows[method]
            if set(subset) not in ({None}, set(SEEDS)):
                raise ValueError(f"Missing Synergy fits for {method}")
            for seed, metrics in subset.items():
                for h, regime in enumerate("RDS"):
                    result = metrics[regime]
                    if result["n"] != (576, 576, 2304)[h]:
                        raise ValueError("Synergy cohort mismatch")
                    pos = (m, j, 0 if seed is None else SEEDS.index(seed), h)
                    regret[pos] = result["regret"]
                    lost[pos] = result["needed_evidence_lost"]
    return dict(synergy_methods=methods, synergy_regret=regret, synergy_lost=lost)


def export(root, dest):
    sources = [root / "configs/reference_values.json", root / "configs/reproduction.yaml"]
    ref = json.loads(sources[0].read_text())
    sections = sources[1].read_text().split("\nresults:\n", 1)[1]
    panel = {}
    for key in ("gate", "synergy"):
        section = sections.split(f"\n  {key}:", 1)[1]
        block = re.split(r"\n  [a-z_0-9]+:", section, maxsplit=1)[0]
        labels = {
            k: name for name, k in re.findall(r"\{id: (\w+), panel_key: (\w+),", block) if k != "null"
        }
        values = ref["panel"][key.title()]["values"]
        if sorted(labels) != sorted(values):
            raise ValueError(f"Panel labels changed for {key}")
        panel[key] = dict(labels=labels, values=values)
    x = gate_rows(root, sources, ref["gate"])
    x.update(synergy_rows(root, sources, ref["synergy"]))
    path = dest / "episodes.npz"
    np.savez_compressed(path, **x)
    expected = dict(
        gate=ref["gate"], synergy={m: ref["synergy"][m]["policies"] for m in MODELS}, panels=panel
    )
    evidence = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        expected=expected,
        sources={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    (dest / "reference.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(__file__).resolve().parent)
