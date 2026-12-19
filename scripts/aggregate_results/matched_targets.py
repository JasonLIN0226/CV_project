"""Check the cohorts and compute paired results for the two matched-supervision experiments."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bounded_memory.evaluation.metrics.motion_v2 import paired

SEEDS = (17, 29, 43)


def summary(stacks, cue=None):
    values = np.asarray(stacks)
    if values.ndim != 3 or values.shape[-1] != 2 or not np.isfinite(values).all():
        raise ValueError("expected finite seed x episode x horizon losses")
    row = {"mse":float(values.mean()), "horizons":values.mean((0, 1)).tolist(),
           "mse_per_seed":values.mean((1, 2)).tolist()}
    if cue is not None:
        row.update(cue_rate=float(np.mean(cue)), cue_per_seed=np.asarray(cue).mean(1).tolist())
    return row


def interval(a, b, families, draws=10000):
    records = [{"rec":{"pair":str(pair)}} for pair in families]
    return paired(np.mean(a, axis=0), np.mean(b, axis=0), records, resamples=draws)


def differences_by_cue(a, b, hit_a, hit_b):
    """Descriptive decomposition across matched seed/episode runs, using evaluation annotations."""
    delta = np.asarray(b) - np.asarray(a)
    hit_a, hit_b = np.asarray(hit_a, dtype=bool), np.asarray(hit_b, dtype=bool)
    groups = {"both":hit_a & hit_b, "only_real":hit_a & ~hit_b,
              "only_imitation":~hit_a & hit_b, "neither":~hit_a & ~hit_b}
    return {key:{"runs":int(mask.sum()), "mean_b_minus_a":float(delta[mask].mean()) if mask.any() else None,
                 "contribution_to_overall_difference":float(delta[mask].sum() / delta.size)}
            for key, mask in groups.items()}


def load_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {key:f[key] for key in f.files}


def fit_pair_rankings(run):
    """Compare candidate rankings from the two fit tables without reading check2 or calling a reader."""
    from bounded_memory import runs

    config = runs.load_config(ROOT / "configs/motion_v2/stats_risk.yaml")
    real_folder = Path(config["fresh"]["tables"])
    files = sorted((run / "fit_tables").glob("*.npy"))
    if len(files) != 2 * config["fresh"]["fit_pairs"]:
        raise ValueError("incomplete fit tables for ranking comparison")
    agreements, excess_losses, same_best = [], [], []
    for f in files:
        real = np.load(real_folder / f.name).mean(axis=0)
        imitation = np.load(f).mean(axis=0)
        if real.shape != imitation.shape:
            raise ValueError(f"mismatched table shapes for {f.name}")
        upper = np.triu_indices_from(real, k=1)
        a, b = real[upper], imitation[upper]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"invalid legal pair costs for {f.name}")
        left, right = np.triu_indices(len(a), k=1)
        da, db = a[left] - a[right], b[left] - b[right]
        untied = (da != 0) & (db != 0)
        if untied.any():
            agreements.append(np.mean((da[untied] < 0) == (db[untied] < 0)))
        excess = float(a[b.argmin()] - a.min())
        excess_losses.append(excess)
        same_best.append(excess == 0.0)
    return {"fit_episodes":len(files), "episodes_with_untied_comparisons":len(agreements),
            "order_agreement":float(np.mean(agreements)), "same_best_pair_rate":float(np.mean(same_best)),
            "mean_real_excess_at_imitation_best":float(np.mean(excess_losses))}


def motion(out, run):
    losses = {k:[] for k in ("real", "imitation", "pafu_fresh", "pafu_registered")}
    hits = {k:[] for k in losses}
    same_pair = []
    ids = families = cues = None
    for seed in SEEDS:
        for stage, names in [("motion", ("real", "imitation")), ("pafu", ("pafu_fresh", "pafu_registered"))]:
            path = out / "motion" / f"{stage}_seed{seed}.npz"
            record = json.loads(path.with_suffix(".json").read_text())
            if record["seed"] != seed or (stage == "motion" and not record["reproduced_arm_a"]):
                raise ValueError(f"wrong run at {path}")
            data = load_arrays(path)
            if ids is None:
                ids, families, cues = data["ids"], data["pairs"], data["cue"]
                unique, counts = np.unique(families, return_counts=True)
                if len(set(ids)) != 1024 or len(unique) != 512 or not np.all(counts == 2):
                    raise ValueError("expected 512 complete check2 scene pairs")
            for key, ref in (("ids", ids), ("pairs", families), ("cue", cues)):
                np.testing.assert_array_equal(data[key], ref)
            for name in names:
                losses[name].append(data[name + "_loss"])
                hits[name].append((data[name + "_kept"] == cues).all(axis=1))
            if stage == "motion":
                same_pair.append((data["real_kept"] == data["imitation_kept"]).all(axis=1))
    teachers = {}
    for shard in range(4):
        data = load_arrays(run / f"full_teacher_{shard}.npz")
        for ep_id, family, values in zip(data["ids"], data["pairs"], data["losses"], strict=True):
            if ep_id in teachers or values.shape != (3, 2):
                raise ValueError("invalid full-history reader record")
            teachers[ep_id] = (family, values)
    if set(teachers) != set(ids):
        raise ValueError("full-history forecasts cover a different cohort")
    for i, ep_id in enumerate(ids):
        assert teachers[ep_id][0] == families[i]
    full = np.stack([teachers[k][1] for k in ids], axis=1)
    teacher_file = out / "motion/full_history_check2.npz"
    with teacher_file.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, ids=ids, pairs=families, reader_seeds=SEEDS, horizons=(3, 6), losses=full)
    teacher_file.with_suffix(".tmp").replace(teacher_file)
    rows = {k:summary(losses[k], hits[k]) for k in losses}
    rows["full_history"] = summary(full)
    rows["full_history"]["mse_per_reader"] = rows["full_history"].pop("mse_per_seed")
    contrasts = {f"{name}_minus_real":interval(losses[name], losses["real"], families)
                 for name in ("imitation", "pafu_fresh", "pafu_registered")}
    contrasts["imitation_minus_real_cue_rate"] = interval(
        np.asarray(hits["imitation"], float)[:, :, None], np.asarray(hits["real"], float)[:, :, None], families)
    return {"task":"Motion v2", "scene_pairs":512, "episodes":1024, "seeds":SEEDS, "horizons":[3, 6],
            "methods":rows, "paired":contrasts, "same_pair_a_b":float(np.mean(same_pair)),
            "fit_pair_rankings":fit_pair_rankings(run),
            "cue_groups":differences_by_cue(np.mean(losses["real"], axis=-1), np.mean(losses["imitation"], axis=-1),
                                            hits["real"], hits["imitation"])}


def validation_markers(folder, corpus, ids, result):
    path = folder / "validation_marker_frames.json"
    markers = result.get("marker_frames")
    if path.exists():
        saved = json.loads(path.read_text())
        if markers is not None and saved != markers:
            raise ValueError("marker annotations changed between seeds")
        markers = saved
    if markers is None:
        metadata = Path(os.environ["BM_SCRATCH"]) / "pusht" / corpus / "evaluation_only"
        markers = {k:json.loads((metadata / f"{k}.json").read_text())["marker_frames"] for k in ids}
    if set(markers) != set(ids) or not all(markers.values()):
        raise ValueError("missing validation marker annotations")
    if not path.exists():
        path.with_suffix(".tmp").write_text(json.dumps(markers) + "\n")
        path.with_suffix(".tmp").replace(path)
    return markers


def pusht(out, version):
    losses = {k:[] for k in ("real", "imitation", "full_history", "pafu")}
    rates = {k:[] for k in ("real", "imitation", "pafu")}
    expected = set()
    families = None
    same_pair = []
    hits_a, hits_b = [], []
    for seed in SEEDS:
        folder = ROOT / "runs/pusht_baselines_20261204" / version / f"seed_{seed}"
        new = out / "pusht" / version / f"seed_{seed}"
        original = json.loads((folder / "controls.json").read_text())
        control = json.loads((new / "controls.json").read_text())
        pafu = json.loads((folder / "pafu_kv_aux.json").read_text())
        teacher = json.loads((folder / "pacc_teacher_full.json").read_text())
        fit = json.loads((new / "training.json").read_text())
        result = json.loads((new / "episodes.json").read_text())
        if (not fit["complete"] or fit["supervision"] != "full_history" or result["supervision"] != "full_history"
                or control["predictor_sha256"] != result["predictor_sha256"]
                or original["predictor_sha256"] != control["predictor_sha256"]
                or (pafu["predictor_sha256"], pafu["seed"], pafu["corpus"]) !=
                   (control["predictor_sha256"], seed, fit["data"])):
            raise ValueError(f"incomplete or incompatible PushT checkpoint in {new}")
        recipe = ROOT / "runs/pusht_cog_20261124" / f"{fit['data']}_retention.json"
        previous_fit = json.loads(recipe.read_text())
        for key in ("counts", "behaviours", "states_per_episode", "dagger_rounds"):
            if fit[key] != previous_fit[key]:
                raise ValueError(f"changed PushT training setting {key} at seed {seed}")
        rounds = fit["training_log"][str(seed)]
        final_round = fit["dagger_rounds"]
        if rounds[-1]["round"] != final_round or any(r.get("resumed") and r["round"] < final_round for r in rounds):
            raise ValueError("the state sampler was reset during training")
        previous_rounds = previous_fit["training_log"][str(seed)]
        for r in rounds:
            if r["states"] != previous_rounds[r["round"]]["states"]:
                raise ValueError(f"number of sampled states changed in round {r['round']}")
        released = original["episodes_by_method"]["deletion_cost"]
        replay = control["episodes_by_method"]["deletion_cost"]
        for field in ("id", "family_id", "kept"):
            np.testing.assert_array_equal(replay[field], released[field])
        for field in ("h6_mse", "h12_mse"):
            np.testing.assert_allclose(replay[field], released[field], rtol=2e-5, atol=1e-6)
        records = {"real":control["episodes_by_method"]["deletion_cost"], "imitation":result["deletion_cost"],
                   "full_history":result["full_history"], "pafu":pafu["episodes"]}
        ids = sorted(records["real"]["id"])
        family_by_id = dict(zip(replay["id"], replay["family_id"], strict=True))
        if expected and set(ids) != expected:
            raise ValueError("different PushT IDs across seeds")
        expected = set(ids)
        for name, record in records.items():
            if len(record["id"]) != 96 or set(record["id"]) != expected:
                raise ValueError(f"missing PushT episodes in {name}")
            reorder = [record["id"].index(k) for k in ids]
            groups = np.asarray([family_by_id[k] for k in ids])
            if "family_id" in record:
                np.testing.assert_array_equal(np.asarray(record["family_id"])[reorder], groups)
            if families is None:
                families = groups
                unique, counts = np.unique(groups, return_counts=True)
                if len(unique) != 32 or not np.all(counts == 3):
                    raise ValueError("expected 32 complete PushT families")
            np.testing.assert_array_equal(families, groups)
            losses[name].append(np.column_stack([record["h6_mse"], record["h12_mse"]])[reorder])
        pairs_a = dict(zip(records["real"]["id"], records["real"]["kept"], strict=True))
        pairs_b = dict(zip(records["imitation"]["id"], records["imitation"]["kept"], strict=True))
        same_pair.append([sorted(pairs_a[k]) == sorted(pairs_b[k]) for k in ids])
        markers = validation_markers(new.parent, fit["data"], ids, result)
        for frames, hits in ((pairs_a, hits_a), (pairs_b, hits_b)):
            hits.append([bool(set(frames[k]).intersection(markers[k])) for k in ids])
        for h, value in zip((6, 12), losses["full_history"][-1].mean(0)):
            np.testing.assert_allclose(value, teacher["scores"][f"h{h}"]["mse"], rtol=2e-5, atol=1e-6)
        rates["real"].append(control["scores"]["deletion_cost"]["marker_hit"])
        rates["imitation"].append(fit["per_seed"][str(seed)]["deletion_cost"]["marker_hit"])
        rates["pafu"].append(pafu["scores"]["marker_hit"])
        np.testing.assert_allclose([np.mean(hits_a[-1]), np.mean(hits_b[-1])],
                                   [rates["real"][-1], rates["imitation"][-1]], rtol=0, atol=1e-12)
    rows = {k:summary(v) for k, v in losses.items()}
    for key in rates:
        rows[key]["marker_rate"] = float(np.mean(rates[key]))
    a, b = np.asarray(losses["real"]), np.asarray(losses["imitation"])
    pafu_h12 = np.asarray(losses["pafu"])[:, :, 1:]
    return {"task":version, "families":32, "episodes":96, "seeds":SEEDS, "horizons":[6, 12],
            "methods":rows, "same_pair_a_b":float(np.mean(same_pair)),
            "marker_groups_h12":differences_by_cue(a[:, :, 1], b[:, :, 1], hits_a, hits_b),
            "paired":{"imitation_minus_real":interval(b, a, families, 50000),
                "imitation_minus_real_h6":interval(b[:, :, :1], a[:, :, :1], families, 50000),
                "imitation_minus_real_h12":interval(b[:, :, 1:], a[:, :, 1:], families, 50000),
                "imitation_minus_pafu_h12":interval(b[:, :, 1:], pafu_h12, families, 50000),
                "imitation_minus_real_marker_rate":interval(np.asarray(hits_b, float)[:, :, None],
                                                          np.asarray(hits_a, float)[:, :, None], families, 50000)}}


def publish_pusht_rows(out, baseline_dir):
    """Export the verified B arm in the existing PushT panel's per-method format."""
    for version in ("v5c", "v5b"):
        for seed in SEEDS:
            subdir = Path(version) / f"seed_{seed}"
            measurements = out / "pusht" / subdir
            fit = json.loads((measurements / "training.json").read_text())
            result = json.loads((measurements / "episodes.json").read_text())
            method = "full_history_imitation"
            row = {"method":method, "version":version, "corpus":fit["data"], "seed":seed,
                   "predictor_sha256":result["predictor_sha256"], "validation_episodes":96,
                   **result["execution"], "scores":fit["per_seed"][str(seed)]["deletion_cost"],
                   "episodes":result["deletion_cost"]}
            dest = baseline_dir / subdir / f"{method}.json"
            dest.with_suffix(".tmp").write_text(json.dumps(row, allow_nan=False) + "\n")
            dest.with_suffix(".tmp").replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("motion", "pusht"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--publish-pusht-to", type=Path, help="add the six verified imitation rows to an existing PushT report")
    args = p.parse_args()
    if args.publish_pusht_to and args.task != "pusht":
        p.error("--publish-pusht-to uses the PushT results")
    result = (motion(args.out, args.run) if args.task == "motion"
              else {v:pusht(args.out, v) for v in ("v5c", "v5b")})
    dest = args.out / f"{args.task}_summary.json"
    dest.with_suffix(".tmp").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    if args.publish_pusht_to:
        publish_pusht_rows(args.out, args.publish_pusht_to)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
