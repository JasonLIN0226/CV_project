"""Export compact, pickle-free evaluation rows and deployment weights from the research tree."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

SEEDS = (17, 29, 43)
CELLS = ("gate/both", "motion/stats", "pusht/clean", "pusht/distractors", "fetch/pickup")
ARMS = ("transfer", "refinement", "prior", "pg")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def folder(runs, arm, cell, seed):
    study = runs / "sampled_value_20261221"
    if arm == "pg":
        return runs / "unified_tuning_20261220/fits" / cell / str(seed)
    if cell == "fetch/pickup":
        sub = "kernel" if arm == "transfer" else arm + "/physical"
        return study / sub / "fits/kernel" / str(seed)
    return study / arm / "fits" / cell / str(seed)


def export(source, out):
    out.mkdir(parents=True, exist_ok=True)
    runs = source / "runs"
    index = {}
    for cell in CELLS:
        for seed in SEEDS:
            name = f"{cell.replace('/', '-')}-{seed}"
            stats = {}
            rows = {}
            for arm in ARMS:
                src = folder(runs, arm, cell, seed)
                meta = json.loads((src / "scores.json").read_text())
                if (meta["seed"] != seed or meta["records"] != digest(src / "records.npz")
                        or meta["policy"] != digest(src / "policy.pt")):
                    raise ValueError(f"Mismatched evidence in {src}")
                stats[arm] = {k: meta[k] for k in ("actor_seed", "seed", "policy", "records", "sources",
                                                   "config", "decisions", "visits", "forecasts", "means")}
                with np.load(src / "records.npz", allow_pickle=False) as raw:
                    for key in raw.files:
                        if key in ("group", "steps", "row"):
                            np.testing.assert_array_equal(raw[key], rows.setdefault(key, raw[key]))
                        else:
                            rows[f"{arm}_{key}"] = raw[key]
                if arm == "transfer":
                    weights = torch.load(src / "policy.pt", map_location="cpu", weights_only=True)
                    np.testing.assert_array_equal(weights["policy.projection"], np.eye(24))
                    if weights["policy.nonlinear"].numel():
                        raise ValueError("Unexpected nonlinear map")
                    actor = {key.split(".")[1]: val.numpy() for key, val in weights.items()
                             if key not in {"policy.projection", "policy.nonlinear"}}
                    np.savez_compressed(out / (name + "-actor.npz"), **actor)
            if cell == "gate/both":
                src = runs / "unified_retention_20261220/baselines" / cell / str(seed)
                meta = json.loads((src / "scores.json").read_text())
                if digest(src / "records.npz") != meta["records"]:
                    raise ValueError("Gate baseline receipt mismatch")
                with np.load(src / "records.npz", allow_pickle=False) as raw:
                    for key in ("row", "group", "steps"):
                        np.testing.assert_array_equal(raw[key], rows[key])
                    for key in raw.files:
                        if key not in rows:
                            rows["baseline_" + key] = raw[key]
            np.savez_compressed(out / (name + ".npz"), **rows)
            index[name] = {"fits": stats, "rows": digest(out / (name + ".npz")),
                           "actor": digest(out / (name + "-actor.npz"))}
    (out / "manifest.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(__file__).parent)
