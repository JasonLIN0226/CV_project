"""Replay the four-task paper comparison from recorded paired outcomes."""

from hashlib import sha256
import json

import numpy as np

SEEDS = (17, 29, 43)
ARMS = ("transfer", "pg", "refinement", "prior")
CELLS = ("gate-both", "motion-stats", "pusht-clean", "pusht-distractors", "fetch-pickup")


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(file, digest):
    require(sha256(file.read_bytes()).hexdigest() == digest, f"Evidence mismatch in {file}")
    return file


def manifest(root):
    data = json.loads((root / "manifest.json").read_text())
    require(set(data) == {f"{cell}-{s}" for cell in CELLS for s in SEEDS}, "Incomplete paper fits")
    return data


def verify(root):
    """Aggregate matched rows after checking all policy and evaluation files."""
    index = manifest(root)
    result = {}
    for cell in CELLS:
        values = {}
        for seed in SEEDS:
            name = f"{cell}-{seed}"
            item = index[name]
            checked(root / (name + "-actor.npz"), item["actor"])
            with np.load(checked(root / (name + ".npz"), item["rows"]), allow_pickle=False) as data:
                for label, mask in (("25", data["steps"] == 23), ("41", data["steps"] == 39)) if cell == "gate-both" else [("all", slice(None))]:
                    _, group, counts = np.unique(data["group"][mask], return_inverse=True, return_counts=True)
                    for arm in ARMS:
                        for metric in ("risk", "success", "route_accuracy", "cue_pair", "cue_kept"):
                            key = f"{arm}_{metric}"
                            if key in data:
                                means = np.bincount(group, weights=data[key][mask]) / counts
                                values.setdefault(f"{label}/{key}", []).append(float(means.mean()))
        result[cell] = {key: float(np.mean(scores)) for key, scores in values.items()}
    return result
