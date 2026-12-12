"""Evaluate PushT retention methods on the released train/validation corpus and frozen predictor.

python scripts/evaluate/pusht_baselines.py --version v5c --data-root DIR --out OUT --seed 17 --device cuda
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bounded_memory.environments.pusht import retention_pusht_cog as retention
from bounded_memory.environments.pusht.corpora import VERSIONS
from bounded_memory.evaluation.heuristics import weaver

P = retention.P
RELEASE = ROOT / "runs/pusht_cog_20261124"
CHEAP = {"controls", "keep_first", "prediction_surprise", "weaver_sparse", "pacc_teacher_full",
         "fm_ijepa_teacher_top2", "fm_dinov2_teacher_top2"}


def prediction_metrics(predictions, kept, episodes, batcher):
    _, _, _, _, _, target = batcher.tensors([(episode, []) for episode in episodes])
    target = target.numpy()
    predictions = np.asarray(predictions)
    if target.shape != predictions.shape or not np.isfinite(predictions).all():
        raise ValueError(f"invalid prediction array {predictions.shape}, expected {target.shape}")
    families = defaultdict(list)
    for i, episode in enumerate(episodes):
        families[episode["family_id"]].append(i)
    if any(len(indices) != 3 for indices in families.values()):
        raise ValueError("a validation family is incomplete")
    row = {"marker_hit": None}
    per_episode = {"id": [e["id"] for e in episodes], "family_id": [e["family_id"] for e in episodes]}
    if kept is not None:
        if len(kept) != len(episodes):
            raise ValueError("retained-frame records do not cover validation")
        hits = []
        for e, frames in zip(episodes, kept):
            if (len(frames) != len(set(frames)) or len(frames) > P.B or
                    any(t < 0 or t > e["query_frame"] - P.R for t in frames)):
                raise ValueError(f"invalid retained frames in {e['id']}: {frames}")
            hits.append(bool(set(frames) & set(e["marker"])))
        row["marker_hit"] = float(np.mean(hits))
        per_episode["kept"] = [[int(t) for t in seq] for seq in kept]
    for hi, horizon in enumerate(P.HORIZONS):
        errs = ((predictions[:, hi] - target[:, hi]) ** 2).mean(-1)
        identified = np.zeros(len(episodes), dtype=bool)
        for ids in families.values():
            distances = ((predictions[ids, hi][:, None] - target[ids, hi][None]) ** 2).mean(-1)
            identified[ids] = distances.argmin(1) == np.arange(len(ids))
        row[f"h{horizon}"] = {"mse": float(np.mean(errs, dtype=np.float64)),
                              "sibling_id": float(identified.mean())}
        per_episode[f"h{horizon}_mse"] = errs.tolist()
        per_episode[f"h{horizon}_sibling_correct"] = identified.tolist()
    return row, per_episode


def controls(data, features, val, model, batcher, bases, seed):
    ckpt = features / "scorers" / f"seed_{seed}.pt"
    if not ckpt.exists():
        ckpt = features / f"{data.name}_retention_ckpt" / f"seed{seed}_round2.pt"
    scorer = retention.Scorer()
    weights = torch.load(ckpt, map_location="cpu", weights_only=False)
    scorer.load_state_dict(weights["scorer"] if "scorer" in weights else weights)
    update = retention.load_online_rules()
    by_episode = {}
    measured = retention.evaluate(retention.EVAL_POLICIES, val, model, batcher, bases, update, seed,
                                  scorer.eval(), episode_results=by_episode)
    reference = json.loads((RELEASE / f"{data.name}_retention.json").read_text())["per_seed"][str(seed)]
    for name, row in measured.items():
        for h in P.HORIZONS:
            for metric in ("mse", "sibling_id"):
                np.testing.assert_allclose(row[f"h{h}"][metric], reference[name][f"h{h}"][metric],
                                           rtol=2e-5, atol=1e-6, err_msg=f"{name} h{h} {metric}")
        np.testing.assert_allclose(row["marker_hit"], reference[name]["marker_hit"], atol=1e-10)
    return {"scores": measured, "episodes_by_method": by_episode}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=["v5b", "v5c"], required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, choices=[17, 29, 43], required=True)
    ap.add_argument("--methods", nargs="+", help="One or more method names, default all I-JEPA methods and controls")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--checkpoint-dir", type=Path)
    ap.add_argument("--force", action="store_true", help="Recompute existing result files")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.methods == ["controls"]:
        comp_methods, dino_methods, other_methods = (), (), ()
    else:
        from bounded_memory.environments.pusht.compression_baselines import COMPRESSION_METHODS, DINO_METHODS
        from bounded_memory.environments.pusht.other_baselines import OTHER_METHODS
        comp_methods, dino_methods, other_methods = COMPRESSION_METHODS, DINO_METHODS, OTHER_METHODS
    known = ("controls", *comp_methods, *other_methods)
    methods = args.methods or known
    if not set(methods) <= set(known) | set(dino_methods):
        ap.error(f"unknown method; available: {[*known, *dino_methods]}")
    corpus = VERSIONS[args.version]["corpus"]
    data, features = args.data_root / corpus, args.data_root / f"{corpus}-ijepa"
    path = features / "predictors" / f"seed_{args.seed}.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    out = args.out / args.version / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    def completed(method):
        dest = out / f"{method}.json"
        if args.force or not dest.exists():
            return False
        old = json.loads(dest.read_text())
        if (old["predictor_sha256"], old["corpus"], old["seed"], old["method"]) != (
                digest, corpus, args.seed, method):
            raise ValueError(f"incompatible existing result at {dest}")
        return True

    pending = [method for method in dict.fromkeys(methods) if not completed(method)]
    if not pending:
        return
    print(f"loading {args.version} seed {args.seed} for {pending}", flush=True)
    splits = ("validation",) if set(pending) <= CHEAP else P.SPLITS
    episodes = P.load(data, features, splits=splits)
    train = [e for e in episodes if e["split"] == "train"]
    val = [e for e in episodes if e["split"] == "validation"]
    if len(val) != 96 or ("train" in splits and len(train) != 2880):
        raise ValueError(f"unexpected release size: train {len(train)}, validation {len(val)}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["seed"] != args.seed or ck["data"] != corpus:
        raise ValueError("predictor checkpoint belongs to a different run")
    model = P.Predictor()
    model.load_state_dict(ck["model"])
    model.eval().requires_grad_(False)
    bases = ck["bases"]
    batcher = P.Batcher(episodes, bases)
    if any(m in dino_methods for m in pending):
        for e in episodes:
            e["fm_visual"] = np.load(args.data_root / f"{corpus}-dinov2" / f"{e['id']}.npy", allow_pickle=False)
    def save(method, result):
        payload = {"method": method, "version": args.version, "corpus": corpus, "seed": args.seed,
                   "predictor_sha256": digest, "validation_episodes": len(val), "torch": str(torch.__version__),
                   "numpy": np.__version__, "python": sys.version.split()[0], "cuda": torch.version.cuda,
                   "device": args.device, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                   "slurm_array": os.environ.get("SLURM_ARRAY_JOB_ID"),
                   "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
                   "slurm_restart_count": int(os.environ.get("SLURM_RESTART_COUNT", "0")),
                   "cluster": os.environ.get("PUSHT_CLUSTER", os.environ.get("SLURM_CLUSTER_NAME", "local")),
                   "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                   **result}
        dest = out / f"{method}.json"
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, allow_nan=False) + "\n")
        tmp.replace(dest)
        print(method, payload.get("scores", {}).get("h12", "replayed"), flush=True)
    if "controls" in pending:
        save("controls", controls(data, features, val, model, batcher, bases, args.seed))
    selected = [m for m in pending if m in other_methods]
    if selected:
        from bounded_memory.environments.pusht.other_baselines import run_other_baselines
        other = run_other_baselines(selected, train, val, model, batcher, bases, args.seed, device=args.device)
        for method in selected:
            scores, by_ep = prediction_metrics(*other[method], val, batcher)
            result = {"scores": scores, "episodes": by_ep}
            if method == "weaver_sparse":
                result["selector"] = {"stride": weaver.STRIDE, "phase": weaver.PHASE, "slots": weaver.SLOTS,
                                      "recent_frames": P.R, "clock": "zero-based video frame",
                                      "initial_memory": [], "admission": "on exit from recent window"}
                index = (data / "observation_index.json").read_bytes()
                result["observation_index_sha256"] = hashlib.sha256(index).hexdigest()
            save(method, result)
    checkpoint_dir = args.checkpoint_dir / args.version if args.checkpoint_dir else features / "literature_checkpoints"
    for method in (m for m in pending if m in (*comp_methods, *dino_methods)):
        if completed(method):
            continue
        from bounded_memory.environments.pusht.compression_baselines import run_compression_baseline
        checkpoint_dir.mkdir(exist_ok=True, parents=True)
        start = time.monotonic()
        training = {}
        pred, kept = run_compression_baseline(method, train, val, model, batcher, bases, args.seed, device=args.device,
                                               checkpoint=checkpoint_dir / f"{method}_seed{args.seed}.pt", metadata=training)
        scores, by_ep = prediction_metrics(pred, kept, val, batcher)
        save(method, {"scores": scores, "episodes": by_ep, "training": training, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
