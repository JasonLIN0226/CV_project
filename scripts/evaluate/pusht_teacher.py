"""Measure how often the released v5c deletion-cost labels would preserve the only remaining cue."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from bounded_memory.environments.pusht import retention_pusht_cog as retention
from bounded_memory.environments.pusht.corpora import VERSIONS


def measure(episodes, checkpoint, corpus, seed):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if weights["seed"] != seed or weights["data"] != corpus:
        raise ValueError(f"Unexpected checkpoint identity in {checkpoint}")
    predictor = retention.P.Predictor()
    predictor.load_state_dict(weights["model"])
    predictor.eval().requires_grad_(False)
    bases = weights["bases"]
    batcher = retention.P.Batcher(episodes, bases)
    update = retention.load_online_rules()
    rngs = {policy: np.random.default_rng(seed + 7) for policy in retention.BEHAVIOURS}
    correct = []
    for episode in episodes:
        marker = set(episode["marker"])
        decisions = []
        for policy, rng in rngs.items():
            retention.rollout(episode, batcher.p[episode["id"]], policy, rng, update, record=decisions)
        critical = [(clock, pool) for clock, pool in decisions if len(marker.intersection(pool)) == 1]
        if critical:
            costs = retention.teacher_energy(predictor, batcher, bases, episode, critical)
            keep_cue = np.array([[frame not in marker for frame in pool] for _, pool in critical])
            cheapest = costs == costs.min(axis=1, keepdims=True)
            correct.extend((keep_cue & cheapest).sum(axis=1) / cheapest.sum(axis=1))
    if not correct:
        raise ValueError("No decisions with one cue frame in the three candidates")
    return {
        "predictor_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "decisions_with_one_marker": len(correct),
        "cue_preserved_ties_averaged": float(np.mean(correct)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    corpus = VERSIONS["v5c"]["corpus"]
    features = args.data_root / f"{corpus}-ijepa"
    episodes = retention.P.load(args.data_root / corpus, features, splits=("validation",))
    if len(episodes) != 96 or len({ep["family_id"] for ep in episodes}) != 32:
        raise ValueError("Expected the released 96 validation episodes from 32 families")
    per_seed = {
        seed: measure(episodes, features / "predictors" / f"seed_{seed}.pt", corpus, seed)
        for seed in (17, 29, 43)
    }
    result = {
        "corpus": corpus,
        "split": "validation",
        "episodes": len(episodes),
        "behavior_policies": retention.BEHAVIOURS,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "per_seed": per_seed,
        "mean_over_seeds": float(np.mean([row["cue_preserved_ties_averaged"] for row in per_seed.values()])),
        "uniform_deletion": 2 / 3,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
