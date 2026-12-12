"""Keep the learned actor and error tables fixed; substitute exact reservoir continuation credit."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from bounded_memory import runs
from bounded_memory.environments.motion_v2 import frozen
from bounded_memory.evaluation.metrics.motion_v2 import final_pair_losses, paired
from bounded_memory.methods.deletion_cost import motion_v2_exact as exact
from scripts.train_scorer import motion_v2_per_step as study


def contrast(own, fixed, eps):
    def describe(x):
        return {"mean": float(x.mean()), "per_seed": x.mean((1, 2)).tolist(), "by_horizon": x.mean((0, 1)).tolist()}
    return {"own": describe(own), "reservoir": describe(fixed),
            "reservoir_minus_own": paired(fixed.mean(0), own.mean(0), eps)}


def disagreements(pk, own, reservoir, path, tolerance=1e-8):
    """Disjoint argmins and own-policy excess of the best reservoir minimizer, on identical states."""
    qs = pk.q.cpu().numpy()
    disagreements = np.zeros(len(qs))
    excess = np.zeros(len(qs))
    for t in range(6, int(qs.max()) + 1):
        e = np.flatnonzero(qs >= t)
        i, j = np.zeros(len(e), int), np.ones(len(e), int)
        if t > 6:
            i, j = path[e, t - 1].T
        a = t - 4
        def branches(values):
            v = values[a].cpu().numpy()
            return np.stack((v[e, j, a], v[e, i, a], v[e, i, j]), axis=-1)
        ours, fixed = branches(own), branches(reservoir)
        at_query = qs[e] == t
        np.testing.assert_allclose(ours[at_query], fixed[at_query], rtol=0, atol=0)
        own_min = ours.min(1, keepdims=True)
        fixed_best = fixed <= fixed.min(1, keepdims=True) + tolerance
        disjoint = ~((ours <= own_min + tolerance) & fixed_best).any(1)
        extra = np.where(fixed_best, ours - own_min, np.inf).min(1)
        disagreements[e] += disjoint & ~at_query
        excess[e] += np.where(at_query, 0, extra)
    return disagreements, excess


def evaluate(assets, cfg, run, out):
    params = cfg["exact_risk"]
    eps, tables, pk = study.split(assets, cfg, range(*params["check2"]), retain_features=True)
    original = ROOT / "runs/motion_v2_per_step_20261210/check2.npz"
    with np.load(original, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], pk.ids)
        np.testing.assert_array_equal(f["seeds"], study.SEEDS)
        np.testing.assert_array_equal(f["arms"], study.ARMS)
        np.testing.assert_array_equal(f["q"], pk.q.numpy())
        own_paths, own_loss, cues = f["kept"], f["position_mse"], f["cue_pair"]
        families = f["scene_pairs"]
    np.testing.assert_array_equal(families, [ep["rec"]["pair"] for ep in eps])
    make = study.scorer_factory("stats", params["width"])
    paths = np.empty_like(own_paths)
    losses = np.full_like(own_loss, np.nan)
    qs = pk.q.numpy()
    idx = np.arange(len(eps))
    final = np.zeros((len(study.ARMS), len(study.SEEDS), len(eps), 2), np.float64)
    disagree, excess, soft_own, soft_fixed = [], [], [], []
    reference = exact.continuation_values(pk)
    for s, seed in enumerate(study.SEEDS):
        checkpoint = run.parent / "motion_v2_stats_20261208/checkpoints" / f"stats_seed{seed}.pt"
        norm, state, _, _ = study.load_saved(checkpoint, "stats", seed, params["width"], "stats")
        own_model = exact.load_state(state, params["width"], "cpu", make)
        suffix = exact.continuation_values(pk, model=own_model, norm=exact.tensor_norm(norm, "cpu"))
        soft_own.append(exact.mean_risk(own_model, exact.tensor_norm(norm, "cpu"), pk))
        d, x = disagreements(pk, suffix, reference, own_paths[0, s])
        disagree.append(d)
        excess.append(x)
        for a, name in enumerate(study.ARMS):
            ckpt = torch.load(run / f"reservoir_{name}_seed{seed}.pt", map_location="cpu", weights_only=False)
            if (ckpt["credit"], ckpt["seed"], ckpt["final_weight"]) != ("reservoir", seed, (1., .5)[a]):
                raise ValueError("fixed continuation checkpoint mismatch")
            model = exact.load_state(ckpt["last"], params["width"], "cpu", make)
            normalizer = exact.tensor_norm(ckpt["norm"], "cpu")
            if a == 0:
                soft_fixed.append(exact.mean_risk(model, normalizer, pk))
            paths[a, s] = exact.greedy(model, normalizer, pk, return_history=True)
            final[a, s] = final_pair_losses(tables, eps, paths[a, s, idx, qs])
    for e, (ep, q) in enumerate(zip(eps, qs)):
        active = slice(6, q + 1)
        selected = paths[:, :, e, active].reshape(-1, q - 5, 2)
        losses[:, :, e, active] = study.forecast_paths(assets, ep, selected).reshape(2, len(study.SEEDS), q - 5, 2)
        if (e + 1) % 128 == 0:
            print(f"replayed {e + 1}/{len(eps)} check2 episodes", flush=True)
    max_error = float(np.abs(losses[:, :, idx, qs] - final).max())
    np.testing.assert_allclose(losses[:, :, idx, qs], final, atol=1e-6, rtol=2e-5)
    losses[:, :, idx, qs] = final
    if not np.array_equal(np.isfinite(losses), np.isfinite(own_loss)):
        raise ValueError("policies scored at different clocks")
    own_final = own_loss[:, :, idx, qs]
    own_kept, fixed_kept = own_paths[:, :, idx, qs], paths[:, :, idx, qs]
    own_cue = (own_kept == cues).all(-1)[..., None].astype(float)
    fixed_cue = (fixed_kept == cues).all(-1)[..., None].astype(float)
    endpoints = {"final_query": (own_final, final), "all_decisions": (np.nanmean(own_loss, 3), np.nanmean(losses, 3)),
                 "cue_pair_at_query": (own_cue, fixed_cue)}
    earlier = qs - 6
    summary = {"objectives": list(study.ARMS), "seeds": list(study.SEEDS), "scene_pairs": len(set(families)),
               "episodes": len(eps), "max_terminal_replay_error": max_error, "job": os.environ.get("SLURM_JOB_ID"),
               "fraction_same_deployed_final_pair_by_objective": (own_kept == fixed_kept).all(-1).mean((1, 2)).tolist(),
               "stochastic_terminal_risk_for_terminal_training": contrast(
                   np.asarray(soft_own)[..., None], np.asarray(soft_fixed)[..., None], eps),
               "same_state_diagnostic": {"n_earlier_decisions": int(earlier.sum() * len(study.SEEDS)),
                   "n_final_decisions_checked": len(eps) * len(study.SEEDS),
                   "earlier_disjoint_count": int(np.sum(disagree)),
                   "earlier_disjoint_fraction": float(np.sum(disagree) / (len(study.SEEDS) * earlier.sum())),
                   "episode_balanced_disjoint_fraction": float((np.array(disagree) / earlier).mean()),
                   "mean_own_excess_of_fixed_minimizer": float(np.sum(excess) / (len(study.SEEDS) * earlier.sum())),
                   "absolute_argmin_tolerance": 1e-8}, "endpoints": {}}
    for name, (own, fixed) in endpoints.items():
        rows = {objective: contrast(own[o], fixed[o], eps) for o, objective in enumerate(study.ARMS)}
        rows["interaction_mixed_minus_terminal"] = paired((fixed[1] - own[1]).mean(0), (fixed[0] - own[0]).mean(0), eps)
        summary["endpoints"][name] = rows
    with (out / "fixed_check2.tmp").open("wb") as f:
        np.savez_compressed(f, ids=pk.ids, scene_pairs=families, q=qs, seeds=study.SEEDS, objectives=study.ARMS,
                            kept=paths, position_mse=losses, cue_pair=cues, argmin_disagreements=disagree,
                            excess_own_cost=excess, soft_terminal_own=soft_own, soft_terminal_reservoir=soft_fixed)
    (out / "fixed_check2.tmp").replace(out / "fixed_check2.npz")
    runs.write_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--seed", type=int, choices=study.SEEDS)
    parser.add_argument("--objective", choices=study.ARMS)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "train" and (args.seed is None or args.objective is None):
        parser.error("training requires a seed and objective")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    cfg = runs.load_config(ROOT / "configs/motion_v2/stats_risk.yaml")
    assets = frozen.load(frozen.Paths.from_config(cfg["assets"]), "cpu")
    if args.stage == "train":
        study.train(assets, cfg, args.run, args.out, args.seed, dense=args.objective == "per_step", reservoir=True)
    else:
        evaluate(assets, cfg, args.run, args.out)


if __name__ == "__main__":
    main()
