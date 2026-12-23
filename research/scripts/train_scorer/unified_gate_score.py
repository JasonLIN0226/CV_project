"""Evaluate the frozen final Gate policies on both test lengths without fitting again."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import unified_gate as gate
from scripts.train_scorer import unified_retention as train


def replay(seed):
    base = train.RECORD / "fits/gate"
    old, new = base / "validation" / str(seed), base / "both" / str(seed)
    meta = json.loads((old / "scores.json").read_text())
    if (meta["env"], meta["variant"], meta["seed"], meta["actor_seed"], meta["smoke"],
        meta["ntrain"], meta["neval"], meta["device"]) != (
            "gate", "validation", seed, train.SEEDS[seed], False, 1024, 192, "cpu"):
        raise ValueError("Unexpected training run")
    if [v["epoch"] for v in meta["history"]] != list(range(1, train.EPOCHS + 1)):
        raise ValueError("Expected the complete final fit")
    for path in (train.__file__, gate.__file__, train.sampler.__file__, train.RECORD / "protocol.md"):
        if train.digest(path) != meta["sources"][Path(path).name]:
            raise ValueError(f"Training source changed at {path}")
    if train.digest(old / "policy.pt") != meta["policy"] or train.digest(old / "records.npz") != meta["records"]:
        raise ValueError("Training output changed")
    if (new / "scores.json").exists():
        raise FileExistsError(new)
    work = gate.paths()[1]
    ref = json.loads((work / "reference.json").read_text())
    if ref["holdout"] != train.digest(work / "manifest.json") or ref["adapter"] != train.digest(gate.__file__):
        raise ValueError("Wrong held-out cohort or adapter")
    device = torch.device("cpu")
    assets = gate._assets(device)
    if ref["seeds"][str(seed)]["predictor"] != assets.predictor_sha256[seed]:
        raise ValueError("Inconsistent frozen world model")
    data = gate.Gate(assets, seed, gate._holdout(assets, tuple(gate.SPLITS)))
    net = train.Actor(meta["feature_dim"])
    net.load_state_dict(torch.load(old / "policy.pt", map_location=device, weights_only=True))
    net.eval().requires_grad_(False)

    def logits(rows, clock, pool):
        return net(data.features(rows, clock, pool), clock, pool)

    scores = train.evaluate(data, logits, torch.Generator().manual_seed(meta["actor_seed"] + 3000))
    np.testing.assert_array_equal(scores["steps"], np.repeat([23, 39], 128))
    new.mkdir(parents=True, exist_ok=True)
    (new / "policy.pt").write_bytes((old / "policy.pt").read_bytes())
    if train.digest(new / "policy.pt") != meta["policy"]:
        raise ValueError("Policy changed during evaluation")
    np.savez_compressed(new / "records.npz", **scores)
    meta.update(variant="both", neval=len(data.eval_ids), training_variant="validation",
                validation_records=meta["records"], evaluation_job=os.getenv("SLURM_JOB_ID"),
                replay_source=train.digest(__file__), holdout=ref["holdout"],
                records=train.digest(new / "records.npz"),
                means={k: float(v.mean()) for k, v in scores.items()
                       if v.ndim == 1 and k not in ("row", "group", "steps")})
    (new / "scores.tmp").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    (new / "scores.tmp").replace(new / "scores.json")
    print("DONE gate both", seed, meta["means"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=train.SEEDS, required=True)
    replay(parser.parse_args().seed)
