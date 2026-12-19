"""Train and replay Motion v2 stats selectors with final-only or mixed per-step supervision."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from bounded_memory import runs
from bounded_memory.environments.motion_v2 import fresh, frozen, step34_core
from bounded_memory.evaluation.metrics.motion_v2 import final_pair_losses, paired
from bounded_memory.methods.deletion_cost import motion_v2 as dc, motion_v2_exact as exact
from scripts.train_scorer.motion_v2_matched_targets import read_fresh
from scripts.train_scorer.motion_v2_exact_risk import load_saved, scorer_factory

FINAL_WEIGHT = 0.5
SEEDS = (17, 29, 43)
ARMS = ("final_only", "per_step")


def weighted_costs(pk, vectors, final_weight=FINAL_WEIGHT):
    """Place earlier charges on post-deletion memories and give each episode total weight one."""
    if not 0 <= final_weight <= 1 or len(vectors) != len(pk.ids):
        raise ValueError("invalid weights or number of episodes")
    qs = pk.q.cpu().tolist()
    if min(qs) < 6:
        raise ValueError("every episode must contain a deletion")
    stages = [None, None]
    for a in range(2, max(qs) - 3):
        stages.append(np.zeros((len(qs), a + 1, a + 1), np.float32))
    for e, (q, values) in enumerate(zip(qs, vectors, strict=True)):
        expected = math.comb(q - 3, 3) - 1
        if values.shape != (expected,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"invalid earlier pair costs for {pk.ids[e]}")
        offset = 0
        for clock in range(6, q):
            a = clock - 4
            i, j = np.triu_indices(a + 1, 1)
            stages[a][e, i, j] = values[offset:offset + len(i)] * ((1 - final_weight) / (q - 6))
            offset += len(i)
    terminal = torch.where(pk.q > 6, final_weight, 1.0).to(pk.loss.dtype)
    return (pk._replace(loss=pk.loss * terminal[:, None, None]),
            [None, None] + [torch.as_tensor(s, device=pk.q.device) for s in stages[2:]])


def split(assets, cfg, indices, retain_features=False):
    root = cfg["fresh"]["root"]
    records = [r for r in fresh.records(root) if r["scene_index"] in indices]
    if len(records) != 2 * len(indices):
        raise ValueError("missing evaluation or training episodes")
    eps = read_fresh(assets, root, records, retain_features)
    tables = dc.load_tables(cfg["fresh"]["tables"], eps)
    return eps, tables, exact.pack(assets, eps, tables, "cpu")


def train(assets, cfg, run, out, seed, *, dense=True, reservoir=False):
    params = cfg["exact_risk"]
    nfit, ndev = cfg["fresh"]["fit_pairs"], cfg["fresh"]["dev_pairs"]
    _, _, fit = split(assets, cfg, range(nfit))
    dev_eps, dev_tables, dev = split(assets, cfg, range(nfit, nfit + ndev))
    stages, earlier_forecasts = None, 0
    if dense:
        vectors = [np.load(run / "earlier_tables" / f"{eid}.npy", allow_pickle=False) for eid in fit.ids]
        fit, stages = weighted_costs(fit, vectors)
        earlier_forecasts = sum(len(v) for v in vectors)
    credit = exact.continuation_values(fit, stages) if reservoir else None
    calibration = json.loads((ROOT / "runs/motion_v2_stats_20261208/exact_risk.json").read_text())["calibration"]
    make = scorer_factory("stats", params["width"])
    norm, state, _, history = exact.train(
        fit, dev, lambda kept: final_pair_losses(dev_tables, dev_eps, kept).mean(),
        seed, "cpu", calibration["alpha"], calibration["greedy_attention"], epochs=params["epochs"],
        batch=params["batch_episodes"], lr=params["lr"], weight_decay=params["weight_decay"],
        width=params["width"], make=make, stage_costs=stages, credit=credit, log=lambda s: print(s, flush=True))
    original_path = run.parent / "motion_v2_stats_20261208/checkpoints" / f"stats_seed{seed}.pt"
    original_norm, _, _, _ = load_saved(original_path, "stats", seed, params["width"], "stats")
    for name in norm:
        np.testing.assert_allclose(norm[name], original_norm[name], atol=1e-7, rtol=1e-6)
    objective = "per_step" if dense else "final_only"
    key = "reservoir_" + objective if reservoir else objective
    weight = FINAL_WEIGHT if dense else 1.0
    path = run / f"{key}_seed{seed}.pt"
    torch.save({"norm": norm, "last": state, "seed": seed, "final_weight": weight,
                "credit": "reservoir" if reservoir else "self"}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    receipt = f"train_{key}_seed{seed}.json" if reservoir else f"train_seed{seed}.json"
    runs.write_json(out / receipt, {
        "seed": seed, "epochs": params["epochs"], "final_weight": weight, "credit": "reservoir" if reservoir else "self",
        "calibration": calibration, "fit_episodes": len(fit.ids),
        "earlier_pair_forecasts_per_reader": earlier_forecasts,
        "final_pair_forecasts_per_reader": sum(math.comb(q - 3, 2) for q in fit.q.tolist()),
        "history": history, "job": os.environ.get("SLURM_JOB_ID")})


@torch.inference_mode()
def forecast_paths(assets, ep, paths):
    """Score all realized paths at their true forecast origins, reusing identical (clock, memory) queries."""
    q = int(ep["rec"]["query"])
    clocks = np.arange(6, q + 1)
    if paths.ndim != 3 or paths.shape[1:] != (len(clocks), 2):
        raise ValueError("expected complete post-deletion histories")
    if np.any(paths[..., 0] < 0) or np.any(paths[..., 0] >= paths[..., 1]) or np.any(paths[..., 1] > clocks - 4):
        raise ValueError("illegal retained pair")
    origins = np.broadcast_to(clocks[None, :, None], paths.shape[:2] + (1,))
    keys, inverse = np.unique(np.concatenate([origins, paths], axis=-1).reshape(-1, 3),
                              axis=0, return_inverse=True)
    loss = np.zeros((len(keys), 2), dtype=np.float64)
    for at in range(0, len(keys), 64):
        block = keys[at:at + 64]
        batch = assets.collate([assets.sample(ep, int(t), [i, j]) for t, i, j in block], assets.device)
        targets = ep["meta"]["states"][block[:, :1] + dc.HORIZONS].astype(np.float64)
        for reader in assets.models:
            predictions = reader(batch).cpu().numpy()
            decoded = assets.decoder.predict(predictions.reshape(-1, predictions.shape[-1])).reshape(-1, 2, 2)
            loss[at:at + len(block)] += np.square(decoded - targets).mean(-1) / len(assets.models)
    return loss[inverse.reshape(-1)].reshape(*paths.shape[:2], 2)


def summarize(values, eps):
    """values [2 arms, seed, episode, horizon], paired over sibling scenes after averaging seeds."""
    if not np.isfinite(values).all():
        raise ValueError("nonfinite endpoint")
    result = {arm: {"mean": float(values[i].mean()), "per_seed": values[i].mean((1, 2)).tolist(),
                    "by_horizon": values[i].mean((0, 1)).tolist()} for i, arm in enumerate(ARMS)}
    result["per_step_minus_final_only"] = paired(values[1].mean(0), values[0].mean(0), eps)
    return result


def evaluate(assets, cfg, run, out):
    params = cfg["exact_risk"]
    eps, tables, pk = split(assets, cfg, range(*params["check2"]), retain_features=True)
    qs = pk.q.numpy()
    ends = np.array([int(ep["meta"]["end"]) for ep in eps])
    cue_pairs = np.array([step34_core.chosen_reference(ep, "b") for ep in eps])
    make = scorer_factory("stats", params["width"])
    paths = []
    final = []
    for arm in ARMS:
        arm_paths, arm_losses = [], []
        for seed in SEEDS:
            if arm == "final_only":
                original = run.parent / "motion_v2_stats_20261208/checkpoints" / f"stats_seed{seed}.pt"
                norm, state, _, _ = load_saved(original, "stats", seed, params["width"], "stats")
            else:
                checkpoint = torch.load(run / f"per_step_seed{seed}.pt", map_location="cpu", weights_only=False)
                if (checkpoint["seed"], checkpoint["final_weight"]) != (seed, FINAL_WEIGHT):
                    raise ValueError("checkpoint identity or training weight differs")
                norm, state = checkpoint["norm"], checkpoint["last"]
            model = exact.load_state(state, params["width"], "cpu", make)
            path = exact.greedy(model, exact.tensor_norm(norm, "cpu"), pk, return_history=True)
            kept = path[np.arange(len(eps)), qs]
            loss = final_pair_losses(tables, eps, kept)
            if arm == "final_only":
                with np.load(ROOT / "runs/matched_targets_20261210/motion" / f"motion_seed{seed}.npz") as old:
                    np.testing.assert_array_equal(old["ids"], pk.ids)
                    np.testing.assert_array_equal(old["real_kept"], kept)
                    np.testing.assert_allclose(old["real_loss"], loss, rtol=0, atol=1e-12)
            arm_paths.append(path)
            arm_losses.append(loss)
        paths.append(arm_paths)
        final.append(arm_losses)
    paths, final = np.array(paths), np.array(final)
    losses = np.full(paths.shape, np.nan, dtype=np.float64)
    for e, (ep, q) in enumerate(zip(eps, qs)):
        active = slice(6, q + 1)
        selected = paths[:, :, e, active].reshape(-1, q - 5, 2)
        losses[:, :, e, active] = forecast_paths(assets, ep, selected).reshape(len(ARMS), len(SEEDS), q - 5, 2)
        if (e + 1) % 128 == 0:
            print(f"replayed {e + 1}/{len(eps)} check2 episodes", flush=True)
    idx = np.arange(len(eps))
    replayed = losses[:, :, idx, qs]
    max_error = float(np.max(np.abs(replayed - final)))
    np.testing.assert_allclose(replayed, final, atol=1e-6, rtol=2e-5)
    losses[:, :, idx, qs] = final
    clocks = np.arange(losses.shape[3])[None, :]
    earlier = (clocks >= 6) & (clocks < qs[:, None])
    def average(mask):
        if not mask.any(1).all():
            raise ValueError("a reporting window is empty for some episodes")
        return np.where(mask[None, None, :, :, None], losses, 0).sum(3) / mask.sum(1)[:, None]
    early = average(earlier)
    kept = paths[:, :, idx, qs]
    hit = (kept == cue_pairs[None, None]).all(-1)[..., None].astype(float)
    measures = {"earlier": early, "all_decisions": average(earlier | (clocks == qs[:, None])),
                "final_query": final, "mixed_objective": FINAL_WEIGHT * final + (1 - FINAL_WEIGHT) * early,
                "earlier_fully_occluded_recent": average(earlier & (clocks >= ends[:, None] + 4)),
                "cue_pair_at_query": hit}
    result = {"arms": list(ARMS), "seeds": list(SEEDS), "scene_pairs": len(set(ep["rec"]["pair"] for ep in eps)),
              "episodes": len(eps), "query_range": [int(qs.min()), int(qs.max())],
              "decision_forecasts_per_policy": int((qs - 5).sum()),
              "matched_final_pair_fraction": float((kept[0] == kept[1]).all(-1).mean()),
              "max_terminal_replay_error": max_error, "job": os.environ.get("SLURM_JOB_ID"),
              "endpoints": {key: summarize(value, eps) for key, value in measures.items()}}
    with (out / "check2.tmp").open("wb") as f:
        np.savez_compressed(f, ids=pk.ids, scene_pairs=[ep["rec"]["pair"] for ep in eps], q=qs, last_visible=ends,
                            arms=ARMS, seeds=SEEDS, kept=paths, position_mse=losses, cue_pair=cue_pairs)
    (out / "check2.tmp").replace(out / "check2.npz")
    runs.write_json(out / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "train" and args.seed is None:
        parser.error("--seed required for training")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    cfg = runs.load_config(ROOT / "configs/motion_v2/stats_risk.yaml")
    assets = frozen.load(frozen.Paths.from_config(cfg["assets"]), "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        train(assets, cfg, args.run, args.out, args.seed)
    else:
        evaluate(assets, cfg, args.run, args.out)


if __name__ == "__main__":
    main()
