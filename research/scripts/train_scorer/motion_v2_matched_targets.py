"""Match the released stats arm's training exactly, replacing only its fit split loss table."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.train_scorer import motion_v2_exact_risk as original
from bounded_memory import runs
from bounded_memory.environments.motion_v2 import episodes, fresh, frozen
from bounded_memory.evaluation.metrics import motion_v2 as metrics
from bounded_memory.methods.deletion_cost import motion_v2 as dc, motion_v2_exact as exact
from bounded_memory.methods.pafu_kv import gate as pafu


def save_predictions(path, records, tables, selections):
    truth = np.array([original.core.chosen_reference(ep, "b") for ep in records])
    arrays = {"ids": np.array([r["rec"]["id"] for r in records]),
              "pairs": np.array([r["rec"]["pair"] for r in records]), "cue": truth}
    for name, kept in selections.items():
        kept = np.asarray(kept, dtype=int)
        last = np.array([r["rec"]["query"] - 4 for r in records])
        if kept.shape != truth.shape or np.any(kept[:, 0] < 0) or np.any(kept[:, 1] > last) or np.any(kept[:, 0] >= kept[:, 1]):
            raise ValueError(f"illegal retained frames for {name}")
        arrays[name + "_kept"] = kept
        arrays[name + "_loss"] = metrics.final_pair_losses(tables, records, kept)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **arrays)
    path.with_suffix(".tmp").replace(path)
    return arrays


def read_fresh(assets, root, records, retain_features):
    out = []
    for rec in records:
        ep = fresh.episode(assets, root, rec)
        if not retain_features:
            ep.pop("z")
        out.append(ep)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("motion", "pafu"))
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    cfg = runs.load_config(ROOT / "configs/motion_v2/stats_risk.yaml")
    params = cfg["exact_risk"]
    paths = frozen.Paths.from_config(cfg["assets"])
    assets = frozen.load(paths, "cpu")
    root, real = cfg["fresh"]["root"], cfg["fresh"]["tables"]
    all_records = fresh.records(root)
    ranges = {"fit":range(cfg["fresh"]["fit_pairs"]), "dev":range(512, 608),
              "check2":range(*params["check2"])}
    splits = {}
    for name, span in ranges.items():
        if name == "dev" and args.stage == "pafu":
            continue
        selected = [r for r in all_records if r["scene_index"] in span]
        if len(selected) != 2 * len(span):
            raise ValueError(f"incomplete {name} split")
        splits[name] = read_fresh(assets, root, selected, retain_features=args.stage == "pafu")
    fit, check = splits["fit"], splits["check2"]
    true_check = dc.load_tables(real, check)
    dest = args.out / "motion"
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / f"{args.stage}_seed{args.seed}.npz"
    if args.stage == "pafu":
        reader = assets.models[(17, 29, 43).index(args.seed)]
        check_views = [episodes.adapt(ep) for ep in check]
        head, training = pafu.train(reader, [episodes.adapt(ep) for ep in fit], args.seed, "cpu")
        selections = {"pafu_fresh": pafu.select(head, check_views, "cpu")}
        # The published project run trained on the original registered training set and saved no head.
        _, registered = episodes.split_episodes(assets, assets.store.manifest["records"], "train")
        refit, registered_training = pafu.train(reader, registered, args.seed, "cpu")
        selections["pafu_registered"] = pafu.select(refit, check_views, "cpu")
        save_predictions(output, check, true_check, selections)
        runs.write_json(output.with_suffix(".json"), {"fit":training, "registered_fit":registered_training,
                        "seed":args.seed, "slurm_job":os.environ.get("SLURM_JOB_ID")})
        return

    dev = splits["dev"]
    fit_tables = dc.load_tables(args.run / "fit_tables", fit)
    dev_tables = dc.load_tables(real, dev)
    fit_pack = exact.pack(assets, fit, fit_tables, "cpu")
    dev_pack = exact.pack(assets, dev, dev_tables, "cpu")
    repo = Path(os.environ["BM_REPO"])
    release = repo / "runs/motion_v2_stats_20261208"
    calibration = json.loads((release / "exact_risk.json").read_text())["calibration"]
    width = params["width"]
    make = original.scorer_factory("stats", width)
    norm, weights, _, history = exact.train(
        fit_pack, dev_pack, lambda kept: metrics.final_pair_losses(dev_tables, dev, kept).mean(),
        args.seed, "cpu", calibration["alpha"], calibration["greedy_attention"],
        epochs=params["epochs"], batch=params["batch_episodes"], lr=params["lr"],
        weight_decay=params["weight_decay"], width=width, make=make, log=lambda msg: print(msg, flush=True))
    ckpt = args.run / f"imitation_stats_seed{args.seed}.pt"
    torch.save({"last":weights, "norm":norm, "seed":args.seed, "config":params}, ckpt)
    original_ckpt = args.run.parent / "motion_v2_stats_20261208/checkpoints" / f"stats_seed{args.seed}.pt"
    a_norm, a_weights, _, _ = original.load_saved(original_ckpt, "stats", args.seed, width, "stats")
    for name in norm:
        np.testing.assert_allclose(norm[name], a_norm[name], rtol=1e-6, atol=1e-7)
    check_pack = exact.pack(assets, check, true_check, "cpu")
    selections = {}
    for name, state, normalizer in [("real", a_weights, a_norm), ("imitation", weights, norm)]:
        model = exact.load_state(state, width, "cpu", make)
        selections[name] = exact.greedy(model, exact.tensor_norm(normalizer, "cpu"), check_pack)
    arrays = save_predictions(output, check, true_check, selections)
    with np.load(release / "parts" / f"stats_seed{args.seed}" / "exact_risk_losses.npz") as previous:
        np.testing.assert_array_equal(previous["episode__check2"], arrays["ids"])
        np.testing.assert_allclose(previous["stats__last__check2"][0], arrays["real_loss"], rtol=0, atol=1e-12)
    runs.write_json(output.with_suffix(".json"), {"seed":args.seed, "settings":params, "calibration":calibration,
                    "history":history, "slurm_job":os.environ.get("SLURM_JOB_ID"), "reproduced_arm_a":True})


if __name__ == "__main__":
    main()
