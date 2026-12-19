"""Validate PushT per-seed outputs and write summary.json and the baseline report."""
import argparse
import base64
from collections import Counter, defaultdict
import json
import math
import mimetypes
from pathlib import Path
import random
from statistics import fmean, mean, quantiles

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "runs/pusht_cog_20261124"
SEEDS = (17, 29, 43)
VERSIONS = ("v5c", "v5b")
GROUPS = {
    "Online policies": {
        "recent_only": "Recent four frames",
        "fifo": "FIFO",
        "first_frame": "Keep the first frame (one slot)",
        "keep_first": "Keep the first two frames",
        "random": "Random deletion",
        "temporal_buckets": "Temporal buckets",
        "reservoir": "Reservoir",
        "visual_diversity": "Visual diversity",
        "prediction_surprise": "Prediction surprise",
        "aux_attention": "Auxiliary reader attention",
        "weaver_sparse": "WEAVER-style sparse memory, stride 5",
        "pafu_kv_aux": "PaFu-KV, write-once",
        "pafu_kv_repo_aux": "PaFu-KV, project rescoring variant",
        "pacc_recurrent": "Compress to Remember, recurrent two slots",
        "fm_ijepa_online": "FrameMorrow, I-JEPA, two slots",
        "fm_dinov2_online": "FrameMorrow, DINOv2, two slots",
        "full_history_imitation": "L2M-style output imitation, matched selector",
        "deletion_cost": "Deletion-cost scorer",
    },
    "Policy variants with access to the full history": {
        "random_pair": "Uniform pair sampled at the query",
        "pacc_full": "Compress to Remember, full history",
        "fm_ijepa_published": "FrameMorrow, I-JEPA, full history",
        "fm_dinov2_published": "FrameMorrow, DINOv2, full history",
    },
    "Reference and teacher policies": {
        "marker": "First and last marker frames (privileged)",
        "pair_oracle": "Exhaustive best pair (+12 target available)",
        "pacc_teacher_full": "Compress to Remember teacher, frozen reader on all slots",
        "pafu_teacher_top2": "PaFu-KV attention teacher (+6 observations available)",
        "fm_ijepa_teacher_top2": "FrameMorrow I-JEPA teacher (+12 observations available)",
        "fm_dinov2_teacher_top2": "FrameMorrow DINOv2 teacher (+12 observations available)",
    },
}
FIXED = ("first_frame", "random_pair", "pair_oracle")

# Display order and colours follow the other task cards. Variants with access to
# the full history and teachers remain explicitly labelled.
PANEL_GROUPS = (
    (None, "gray", ("recent_only",)),
    (None, "orange", ("marker", "pair_oracle")),
    ("Project baselines", "aqua", ("fifo", "first_frame", "keep_first", "random", "temporal_buckets",
                                   "reservoir", "visual_diversity", "prediction_surprise", "aux_attention", "random_pair")),
    ("Literature baselines", "yellow", ("weaver_sparse", "pafu_kv_aux", "pafu_kv_repo_aux", "pacc_recurrent", "pacc_full",
                                        "fm_ijepa_online", "fm_dinov2_online", "fm_ijepa_published", "fm_dinov2_published",
                                        "full_history_imitation")),
    ("Teacher references", "orange", ("pacc_teacher_full", "pafu_teacher_top2",
                                      "fm_ijepa_teacher_top2", "fm_dinov2_teacher_top2")),
    ("Ours", "blue", ("deletion_cost",)),
)


def read_version(root, version):
    predictor_path, = RELEASE.glob(f"*-{version}-*t960*predictor.json")
    predictor = json.loads(predictor_path.read_text())["per_seed"]
    measured, provenance = {}, {}
    expected_ids = None
    for seed in SEEDS:
        directory = root / version / f"seed_{seed}"
        replay_path = directory / "controls.json"
        if not replay_path.exists():
            continue
        replay = json.loads(replay_path.read_text())
        controls = replay.get("episodes_by_method", {})
        if controls:
            ids = controls["deletion_cost"]["id"]
            if len(set(ids)) != 96 or len(ids) != 96 or (expected_ids is not None and set(ids) != expected_ids):
                raise ValueError(f"inconsistent validation cohort at {replay_path}")
            expected_ids = set(ids)
            if any(set(row["id"]) != expected_ids or len(row["id"]) != 96 for row in controls.values()):
                raise ValueError(f"inconsistent control cohorts at {replay_path}")
        rows, jobs, execution = dict(replay["scores"]), {"controls": replay["slurm_job"]}, {}
        for name in FIXED:
            row = predictor[str(seed)][name]
            rows[name] = {**row, "marker_hit": row.get("oracle_pair_contains_marker_frame")}
        for path in sorted(directory.glob("*.json")):
            result = json.loads(path.read_text())
            name = path.stem
            if (result["seed"], result["version"], result["method"], result["predictor_sha256"],
                result["validation_episodes"]) != (seed, version, name, replay["predictor_sha256"], 96):
                raise ValueError(f"incompatible {path}")
            execution[name] = {key: result[key] for key in
                               ("slurm_job", "slurm_array", "slurm_array_task", "slurm_restart_count", "device", "torch", "numpy",
                                "python", "cuda", "gpu") if result.get(key) is not None}
            # The initial December outputs predate the cluster metadata field.
            historical_cluster = "Empire" if root.name == "pusht_baselines_20261204" else "unrecorded"
            execution[name]["cluster"] = result.get("cluster", historical_cluster)
            if name == "controls":
                continue
            if name in rows:
                raise ValueError(f"duplicate method {name}")
            rows[name] = result["scores"]
            jobs[name] = result["slurm_job"]
            episodes = result["episodes"]
            ids = episodes["id"]
            if len(set(ids)) != 96 or len(ids) != 96 or (expected_ids is not None and set(ids) != expected_ids):
                raise ValueError(f"inconsistent validation cohort at {path}")
            for h in ("h6", "h12"):
                for metric, key in (("mse", "mse"), ("sibling_id", "sibling_correct")):
                    vals = episodes[f"{h}_{key}"]
                    if len(vals) != 96 or not math.isclose(mean(vals), rows[name][h][metric], abs_tol=1e-7):
                        raise ValueError(f"episode mean disagrees with {path}")
        measured[seed] = rows
        provenance[seed] = {"predictor_sha256": replay["predictor_sha256"], "jobs": jobs, "execution": execution}
    return measured, provenance


def aggregate(root):
    summaries, pending, provenance = {}, [], {}
    for version in VERSIONS:
        seeds, provenance[version] = read_version(root, version)
        summaries[version] = {}
        for group in GROUPS.values():
            for name in group:
                ready = [s for s in SEEDS if name in seeds.get(s, {})]
                if tuple(ready) != SEEDS:
                    pending.append({"version": version, "method": name, "seeds_done": ready})
                    continue
                rows = [seeds[s][name] for s in SEEDS]
                hits = [r.get("marker_hit") for r in rows]
                summaries[version][name] = {
                    "marker_hit": None if any(x is None for x in hits) else mean(hits),
                    **{h: {m: mean(r[h][m] for r in rows) for m in ("mse", "sibling_id")} for h in ("h6", "h12")},
                    "h12_mse_by_seed": {str(s): seeds[s][name]["h12"]["mse"] for s in SEEDS},
                }
    summary = {"seeds": SEEDS, "validation_episodes_per_seed": 96, "complete": not pending,
               "groups": GROUPS, "versions": summaries, "pending": pending, "provenance": provenance}
    fingerprints = {}
    for version in VERSIONS:
        hashes = {}
        for cluster in ("empire", "torch"):
            audit = root / f"dinov2_{version}_{cluster}.json"
            if audit.exists():
                hashes[cluster] = json.loads(audit.read_text())
        if hashes:
            if any(v != next(iter(hashes.values())) or v["episodes"] != 2976 for v in hashes.values()):
                raise ValueError(f"incomplete or different {version} DINOv2 descriptor collections")
            fingerprints[version] = hashes
    if fingerprints:
        summary["dinov2_fingerprints"] = fingerprints
    available = summaries["v5c"]
    candidates = [key for key in GROUPS["Online policies"] if key in available and key != "deletion_cost"]
    if candidates and "deletion_cost" in available:
        best = min(candidates, key=lambda key: available[key]["h12"]["mse"])
        comparison = paired_comparison(root, best)
        if comparison is not None:
            expected = available[best]["h12"]["mse"] - available["deletion_cost"]["h12"]["mse"]
            if not math.isclose(comparison["mse_difference"], expected, abs_tol=1e-7):
                raise ValueError("family pairing does not reproduce the reported means")
            summary["v5c_best_online_vs_ours"] = comparison
        elif not pending:
            raise ValueError("missing paired validation losses in completed report")
    return summary


def paired_comparison(root, best):
    differences = defaultdict(list)
    shared_families = None
    for seed in SEEDS:
        path = root / "v5c" / f"seed_{seed}"
        controls = json.loads((path / "controls.json").read_text()).get("episodes_by_method")
        if not controls:
            return None
        ours = controls["deletion_cost"]
        if best in controls:
            other = controls[best]
        elif (path / f"{best}.json").exists():
            other = json.loads((path / f"{best}.json").read_text())["episodes"]
        else:
            raise ValueError(f"no per-episode losses for {best}")
        baseline = dict(zip(other["id"], other["h12_mse"], strict=True))
        if set(baseline) != set(ours["id"]) or len(baseline) != 96:
            raise ValueError(f"episode ID mismatch at seed {seed}")
        membership = dict(zip(ours["id"], ours["family_id"], strict=True))
        if set(Counter(membership.values()).values()) != {3} or (
                shared_families is not None and membership != shared_families):
            raise ValueError(f"inconsistent scene families at seed {seed}")
        shared_families = membership
        for eid, family, loss in zip(ours["id"], ours["family_id"], ours["h12_mse"], strict=True):
            differences[family].append(baseline[eid] - loss)
    if len(differences) != 32 or any(len(xs) != 3 * len(SEEDS) for xs in differences.values()):
        raise ValueError("expected three siblings at three seeds in every scene family")
    family_means = [fmean(differences[k]) for k in sorted(differences)]
    rng = random.Random(20261204)
    draws = [fmean(rng.choices(family_means, k=len(family_means))) for _ in range(50000)]
    bounds = quantiles(draws, n=40, method="inclusive")
    return {"baseline": best, "mse_difference": fmean(family_means), "percentile_ci95": [bounds[0], bounds[-1]],
            "scene_families": len(family_means), "bootstrap_draws": len(draws), "bootstrap_seed": 20261204}


def table_cell(row):
    if row is None:
        return ["pending", "—", "—"]
    hit = "—" if row["marker_hit"] is None else f"{100 * row['marker_hit']:.1f}%"
    return [f"{row['h12']['mse']:.4f}", f"{row['h12']['sibling_id']:.3f}", hit]


def update_study(path, summary):
    methods = ("deletion_cost", "full_history_imitation", "weaver_sparse", "pafu_kv_aux", "pafu_kv_repo_aux", "pacc_recurrent", "fm_ijepa_online",
               "fm_dinov2_online", "pacc_full", "fm_ijepa_published", "fm_dinov2_published")
    labels = {name: label for group in GROUPS.values() for name, label in group.items()}
    text = ["", "Three-seed validation MSE at query +12, lower is better.", "",
            "| Method | v5c with distractors | v5b without distractors |", "|---|---:|---:|"]
    for key in methods:
        cells = [table_cell(summary["versions"][v].get(key))[0] for v in VERSIONS]
        text.append("| " + " | ".join([labels[key], *cells]) + " |")
    start, end = "<!-- pusht-literature:begin -->", "<!-- pusht-literature:end -->"
    original = path.read_text()
    if original.count(start) != 1 or original.count(end) != 1:
        raise ValueError(f"missing unique table markers in {path}")
    before, rest = original.split(start)
    _, after = rest.split(end)
    path.write_text(before + start + "\n" + "\n".join(text) + "\n\n" + end + after)


def report(summary, compressor_check=None):
    lines = [
        "# PushT retention baselines", "",
        "Each method predicts the same 96 validation episodes from 32 scene families with frozen predictor "
        "seeds 17, 29 and 43. v5c includes distractor dots. v5b uses the same marker without distractors. "
        "Each dataset provides 2,880 training episodes. At the query, the frozen predictor always receives "
        "the four recent frames and the same known action plan.", "",
        "MSE is the mean squared error at query +12 over 5,120 standardized I-JEPA features. Lower is "
        "better. Sibling ID is the fraction of predictions closest to the correct sibling's target (chance "
        "1/3). Marker hit is the fraction of memories containing a marker frame. A dash indicates that the "
        "metric is unavailable or has no frame-level interpretation. Each number is the mean of three seeds.",
    ]
    if summary["pending"]:
        lines += ["", "Rows marked pending are awaiting one or more predictor seeds."]
    paired = summary.get("v5c_best_online_vs_ours")
    if paired:
        name = GROUPS["Online policies"][paired["baseline"]]
        lo, hi = paired["percentile_ci95"]
        qualifier = ("Among the online policies with three completed v5c runs" if
                     any(item["version"] == "v5c" for item in summary["pending"]) else "On v5c")
        lines += ["", f"{qualifier}, **{name}** has the lowest online baseline +12 MSE. "
                  f"Its paired difference from the deletion-cost scorer is "
                  f"**{paired['mse_difference']:+.4f}** (baseline minus scorer, 95% interval "
                  f"[{lo:+.4f}, {hi:+.4f}]). We average each family's three siblings and three fixed predictor "
                  "seeds before drawing 50,000 bootstrap samples of the 32 families. This pointwise, unadjusted "
                  "interval covers the named comparison at the three fixed seeds. The ranking uses these same validation families."]
    for title, methods in GROUPS.items():
        lines += ["", f"## {title}", "", "| Method | v5c MSE | v5c sibling ID | v5c marker hit | "
                  "v5b MSE | v5b sibling ID | v5b marker hit |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name, label in methods.items():
            cells = [s for v in VERSIONS for s in table_cell(summary["versions"][v].get(name))]
            lines.append("| " + " | ".join([label, *cells]) + " |")
    lines += ["", "## Method details", "",
              "- WEAVER-style sparse memory keeps the last two frames divisible by five as they leave the recent window. "
              "Both PushT settings use four recent frames and the original predictor. The published model uses six sparse frames. "
              "[WEAVER, Table 2](https://arxiv.org/html/2606.13672v2)",
              "- The frozen predictor pools slots by their mean and maximum. PaFu-KV uses an auxiliary attention "
              "reader trained on the PushT training split. That reader supplies supervision to the write-once and "
              "rescoring students. Each deployed student selects frames using past inputs, and the original frozen "
              "predictor scores those frames. Auxiliary reader attention uses its weights directly during online "
              "selection. The privileged PaFu-KV teacher also sees six observations after the query.",
              "- Compress to Remember distils the same frozen predictor evaluated with every eligible frame. "
              "The recurrent version maintains two synthetic items throughout an episode. The full-history "
              "version compresses at the query. The teacher uses more slots than the two seen in predictor training.",
              "- L2M-style output imitation trains the same deletion scorer, with each candidate pair scored "
              "against the frozen reader’s full-history forecast. Both arms are evaluated against the observed future. "
              "[Paired Motion and PushT results](../matched_targets_20261210/README.md)",
              "- FrameMorrow uses its causal selector and future-similarity target. The full-history variant "
              "ranks all eligible frames at the query using the planned actions. The online variant scores three "
              "candidates at each eviction using executed actions. DINOv2 uses the frozen ViT-B/14 class token. "
              "The I-JEPA variant uses the project features. Each selector trains for ten epochs and takes "
              "its best checkpoint on a 10% holdout of training families. Both encoders pass the selected "
              "frames through the same PushT predictor.",
              "- Prediction surprise scores the error of an earlier +6 forecast after the observation arrives. "
              "The forecast extends the last observed action. Keep-first retains frames 0 and 1.",
              "- The exhaustive best pair uses the realized target for frame selection. The marker reference "
              "uses the labeled marker times. Both are privileged references."]
    if compressor_check:
        a = compressor_check["ablations"]
        lines += ["", f"On v5c predictor seed 17, the reader mapped both learned compressor slot pairs to "
                  f"near-zero embeddings. Replacing one synthetic slot with a real marker frame lowered the "
                  f"full-history compressor's +12 MSE from {a['full']['h12_mse']:.4f} to "
                  f"{a['full_replace_first_with_marker']['h12_mse']:.4f}. "
                  "[Measured checkpoint audit](v5c_pacc_seed17_check.json) · [Replay code](check_pacc.py)"]
    lines += ["", "## Reproduction", "",
              "The six WEAVER runs used four CPU threads on Torch. On Empire, the CPU control replays used four threads and the PaFu-KV fits used eight, with "
              "PyTorch 2.6.0. Its GPU fits used PyTorch 2.11.0 with CUDA 13.0. Empire encoded the DINOv2 "
              "descriptors using Transformers 4.57.1 at checkpoint revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`."]
    torch_envs = {(entry["python"], entry["torch"], entry["cuda"], entry["gpu"])
                  for by_seed in summary["provenance"].values() for seed in by_seed.values()
                  for entry in seed["execution"].values()
                  if entry.get("cluster") == "Torch" and entry["device"].startswith("cuda")}
    if torch_envs:
        lines += ["", "The transferred FrameMorrow fits used these NYU Torch environments.",
                  "", "| Python | PyTorch | CUDA | GPU |", "|---|---|---|---|"]
        lines.extend("| " + " | ".join(env) + " |" for env in sorted(torch_envs))
    for version, checks in summary.get("dinov2_fingerprints", {}).items():
        if "empire" in checks and "torch" in checks:
            source = checks["empire"]
            lines += ["", f"{version} has {source['episodes']:,} DINOv2 episode arrays. The Empire source "
                      f"and Torch copy both hash to `{source['descriptor_sha256']}`. "
                      f"[Empire digest](dinov2_{version}_empire.json) · [Torch digest](dinov2_{version}_torch.json)"]
    lines += ["",
              "The release revision is `4abc014237a2cb365c61a2bd43a2352bf541a772` of "
              "[the training and validation bundle](https://huggingface.co/datasets/cv-project-team5guys/pusht-hidden-cog-v1). "
              "The scorer checkpoints for the control replay are `<corpus>-ijepa/scorers/seed_<seed>.pt`. "
              "The evaluator also accepts the round-2 checkpoint layout produced by `pusht.retention`. "
              "Each site saves its compressor and FrameMorrow checkpoints under "
              "`<corpus>-ijepa/literature_checkpoints/`.",
              "", "Run `scripts/encode/dinov2_pusht.py` for DINOv2 descriptors. Its "
              "`--verify-only fingerprint.json` option hashes each episode array in ID order. "
              "Run `scripts/evaluate/pusht_baselines.py` for per-seed metrics. The reproduction manifest supplies the "
              "version, seed, paths and resources. The control replay checks every published retention result for the "
              "same checkpoint. The one-frame, random-pair and exhaustive-pair references come from the original "
              "[predictor report](../pusht_cog_20261124/README.md).",
              "", "[Per-seed MSE, +6 and +12 means, Slurm clusters and jobs, software versions and predictor hashes](summary.json). "
              "Per-episode errors, sibling decisions and discrete retained-frame indices are in the individual "
              "method files under `v5c/seed_*/` and `v5b/seed_*/`."]
    return "\n".join(lines) + "\n"


def pusht_panel_figure(summary, version, labels):
    scores = summary["versions"][version]
    pending = {entry["method"]: len(entry["seeds_done"])
               for entry in summary["pending"] if entry["version"] == version}
    figure = {"type": "bars", "metric": f"Latent MSE at +12, {version} validation",
              "direction": "lower is better", "decimals": 4, "max": 1, "ticks": [0, .25, .5, .75, 1],
              "rows": [], "values": {}, "who": {}, "notes": {}, "pending": {}}
    for group, _, keys in PANEL_GROUPS:
        if group:
            keys = sorted(keys, key=lambda key: scores[key]["h12"]["mse"] if key in scores else math.inf)
        for key in keys:
            row = f"pusht_{key}"
            figure["rows"].append(row)
            _, _, variant = labels[key].partition(", ")
            if key == "random_pair":
                variant = "full history at query"
            if variant:
                figure["who"][row] = variant
            if key not in scores:
                figure["pending"][row] = f"{pending[key]}/3 seeds"
                continue
            result = scores[key]
            figure["values"][row] = result["h12"]["mse"]
            note = f"Sibling ID {result['h12']['sibling_id']:.1%}. +6 MSE {result['h6']['mse']:.4f}."
            if result["marker_hit"] is not None:
                note += f" Marker kept in {result['marker_hit']:.1%} of episodes."
            figure["notes"][row] = note
    return figure


def add_motion_baselines(unit, methods, result_dir):
    result = json.loads((result_dir / "summary.json").read_text())
    prior = json.loads((result_dir / "burst_motion.json").read_text())["motion_v2_literature"]["intervals"]
    fig = unit["figure"]
    fig["metric"] = "Position MSE at +3, ordinary validation"
    for key, name in [("attention", "baseline/attention"), ("fifo", "baseline/fifo"), ("oracle", "reference/b"),
                      ("ours", "student/set/use_time_position")]:
        fig["values"][key] = result["intervals"]["ordinary"][name]["mse"][0]
    # The November template reserved three generic rows. The live chart has one row for each budget and encoder.
    fig["rows"] = [k for k in fig["rows"] if k not in ("pafu", "c2r", "fm", "ours")]
    oracle = "motion_best_pair"
    methods.append({"key": oracle, "label": "Best pair in hindsight", "color": "orange"})
    fig["rows"].insert(fig["rows"].index("oracle") + 1, oracle)
    fig["values"][oracle] = result["intervals"]["ordinary"]["reference/posthoc_best"]["mse"][0]
    groups = defaultdict(list)
    for name, meta in result["methods"].items():
        if "/" in name:
            continue
        key = "motion_" + name
        label, _, variant = meta["label"].partition(", ")
        reference = meta["memory"] in ("privileged future", "teacher full history")
        group = "Teacher references" if reference else (
            "Full-history literature baselines" if meta["memory"] == "full history" else "Two-slot literature baselines")
        methods.append({"key": key, "label": label, "color": "orange" if reference else "yellow", "group": group})
        fig["who"][key] = variant or meta["memory"]
        rows = [result["intervals"][i].get(name) for i in ("ordinary", "long_gap")]
        if all(rows):
            ordinary, long_gap = rows
            fig["values"][key] = ordinary["mse"][0]
            note = (f"Ordinary +6 {ordinary['mse'][1]:.6f}. Long gap +3 {long_gap['mse'][0]:.6f}, "
                    f"+6 {long_gap['mse'][1]:.6f}.")
            if ordinary["both_cues"] is not None:
                note += f" Both cue frames retained in {ordinary['both_cues']:.1%} of ordinary episodes."
            fig["notes"][key] = note
        elif "literature/" + name in prior["ordinary"]:
            previous = prior["ordinary"]["literature/" + name]
            fig["values"][key] = previous["+3"]
            fig["notes"][key] = "November Burst run. Ordinary +6 " + str(previous["+6"]) + "."
        else:
            fig.setdefault("pending", {})[key] = "awaiting scores"
        groups[group].append(key)
    for group in ("Two-slot literature baselines", "Full-history literature baselines", "Teacher references"):
        fig["rows"].extend(sorted(groups[group], key=lambda k: fig["values"].get(k, math.inf)))
    fig["rows"].append("ours")
    top = max(.03, math.ceil(max(fig["values"].values()) * 100) / 100)
    fig["max"], fig["ticks"] = top, [n / 100 for n in range(round(top * 100) + 1)]
    unit["footnote"] = ("All methods use the same three frozen readers. Each literature row shows ordinary +3 "
                        "error. Hover or focus for the +6 and long-gap results. The deletion-cost student kept "
                        "its initial weights on all three seeds.")
    matched = result_dir.parent / "matched_targets_20261210" / "motion_summary.json"
    if matched.exists():
        rows = json.loads(matched.read_text())["methods"]
        unit["footnote"] += (
            " On the separate 512 check2 pairs, mean +3/+6 MSE was "
            f"{rows['real']['mse']:.5f} for the observed-future stats selector, "
            f"{rows['imitation']['mse']:.5f} for the same selector trained by full-history imitation, "
            f"and {rows['pafu_fresh']['mse']:.5f} for write-once PaFu-KV."
        )
    credit = result_dir.parent / "motion_v2_continuation_20261210" / "summary.json"
    if credit.exists():
        contrast = json.loads(credit.read_text())["endpoints"]["final_query"]["final_only"]["reservoir_minus_own"]
        lo, hi = contrast["ci95"]
        unit["footnote"] += (
            f" Pricing later drops with a fixed reservoir changed terminal MSE by {contrast['difference']:+.6f} "
            f"relative to the selector’s own continuation (paired 95% interval [{lo:+.6f}, {hi:+.6f}])."
        )


def add_gate_weaver(unit, methods, result_dir):
    values = []
    cohort = None
    for seed in SEEDS:
        path = result_dir / "gate" / f"weaver_sparse_seed{seed}.json"
        run = json.loads(path.read_text())
        ids = {(row["episode"], row["horizon"]) for row in run["rows"]}
        if (run["seed"] != seed or run["task"] != "weaver_sparse" or len(ids) != 384 or len(run["rows"]) != 384
                or {h for _, h in ids} != {3, 6} or (cohort is not None and ids != cohort)):
            raise ValueError(f"incomplete Gate validation cohort at {path}")
        cohort = ids
        values.extend(row["route_accuracy"] for row in run["rows"])
    key = "gate_weaver_sparse"
    methods.append({"key": key, "label": "WEAVER-style sparse memory", "color": "yellow", "group": "Literature baselines"})
    fig = unit["figure"]
    fig["values"][key] = 100 * fmean(values)
    start = fig["rows"].index("c2r")
    end = fig["rows"].index("ours")
    fig["rows"][start:end] = sorted([*fig["rows"][start:end], key], key=fig["values"].get, reverse=True)
    fig["who"][key] = "stride 5, two older frames"
    fig["notes"][key] = "192 validation episodes, forecasts at +3 and +6, three frozen readers."


def write_panel(root, summary):
    reference = ROOT / "reports/memory_results_20261111"
    spec = json.loads((reference / "spec/spec.json").read_text())
    *historical, pusht = spec.pop("units")
    if not pusht["name"].startswith("PushT"):
        raise ValueError("Expected the PushT task after Motion in the reference panel")
    motion_results = ROOT / "runs/motion_v2_baselines_20261204"
    for unit in historical:
        if unit["name"] == "Motion v2":
            add_motion_baselines(unit, spec["methods"], motion_results)
        if unit["name"] == "Gate":
            add_gate_weaver(unit, spec["methods"], motion_results)
        if unit["name"] == "Synergy":
            unit["footnote"] = ("Zero regret is the lowest prediction loss from keeping any two original cards. "
                                "Compress to Remember blends all three into two learned slots, so it can score below zero. "
                                "The second reader’s regret appears on hover or keyboard focus. The stride-5 WEAVER rule "
                                "can keep at most one of the three consecutive candidate frames, and Synergy requires two.")
        for row in unit.get("example", {}).get("rows", []):
            images = []
            for name in row["images"]:
                mime = mimetypes.guess_type(name)[0]
                encoded = base64.b64encode((reference / "spec" / name).read_bytes()).decode()
                images.append(f"data:{mime};base64,{encoded}")
            row["images"] = images

    labels = {key: label for group in GROUPS.values() for key, label in group.items()}
    for group, color, keys in PANEL_GROUPS:
        for key in keys:
            method = {"key": f"pusht_{key}", "label": labels[key].partition(", ")[0], "color": color}
            if group:
                method["group"] = group
            spec["methods"].append(method)

    examples = json.loads((ROOT / "runs/pusht_baselines_20261204/panel_examples.json").read_text())
    spec.update(page_title="Bounded visual memory results", title="Bounded visual memory results",
                subtitle="4 recent frames + 2 memory slots · frozen predictors",
                intro="Each task uses its own prediction metric. Methods are ranked within each group.",
                views=[])
    for version in VERSIONS:
        distractors = "with distractors" if version == "v5c" else "without distractors"
        setup = ("A red dot marks the block’s centre of gravity for three early frames. "
                 "After the marker disappears, a push turns the block according to its centre of gravity.")
        if version == "v5c":
            setup += " Additional dots distract from the marker."
        footnote = ("Sibling ID is the fraction of predictions closest to the correct sibling’s target (chance 1/3). "
                    "Hover over a row or focus it for sibling ID and marker retention.")
        paired = summary.get("v5c_best_online_vs_ours")
        if version == "v5c" and paired:
            lo, hi = paired["percentile_ci95"]
            footnote += (f" {labels[paired['baseline']]} minus our scorer is {paired['mse_difference']:+.4f} MSE "
                         f"(paired 95% interval [{lo:+.4f}, {hi:+.4f}], 32 validation families, fixed seeds).")
        unit = {"name": pusht["name"],
                "facts": [["Setup", setup], ["Data", "2,880 training episodes and 96 validation episodes "
                                          "from 32 validation families. Three frozen predictors."]],
                "example": examples[version], "figure": pusht_panel_figure(summary, version, labels), "footnote": footnote}
        spec["views"].append({"name": f"{version} {distractors}", "units": [*historical, unit]})

    payload = json.dumps(spec, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = (reference / "panel_template.html").read_text()
    head, body = template.replace("__PAGE_TITLE__", spec["page_title"]).split('<div class="page" id="page"></div>')
    # Both datasets use the reference renderer. Place its native view buttons on the only card they change.
    controls = """<script>
const picker = document.querySelector('#page > .views');
picker.setAttribute('aria-label', 'PushT dataset');
function attachPushTControls(event) {
  if (event && !event.target.closest('button')) return;
  const card = document.querySelector('.units > .unit:last-child');
  card.id = 'pusht';
  card.querySelector('.right').prepend(picker);
  const links = document.createElement('p');
  links.className = 'foot';
  for (const [name, path] of [['Full PushT report', 'README.md'], ['Per-seed results', 'summary.json'],
                              ['Matched training targets', '../matched_targets_20261210/README.md']]) {
    const link = document.createElement('a');
    link.href = path;
    link.textContent = name;
    if (links.childElementCount) links.append(' · ');
    links.append(link);
  }
  card.querySelector('.left').append(links);
  const motion = document.querySelector('.units > .unit:nth-child(3)');
  motion.id = 'motion-v2';
  const motionLink = document.createElement('a');
  motionLink.href = '../motion_v2_baselines_20261204/README.md';
  motionLink.textContent = 'Full Motion results, both horizons and gaps';
  const motionFoot = document.createElement('p');
  motionFoot.className = 'foot';
  const matchedLink = document.createElement('a');
  matchedLink.href = '../matched_targets_20261210/README.md';
  matchedLink.textContent = 'Paired check2 results';
  const creditLink = document.createElement('a');
  creditLink.href = '../motion_v2_continuation_20261210/README.md';
  creditLink.textContent = 'Who makes later evictions?';
  const stepLink = document.createElement('a');
  stepLink.href = '../motion_v2_per_step_20261210/README.md';
  stepLink.textContent = 'Per-step forecast results';
  motionFoot.append(motionLink, ' · ', matchedLink, ' · ', stepLink, ' · ', creditLink);
  motion.querySelector('.left').append(motionFoot);
  if (event) picker.querySelector('[aria-pressed="true"]').focus({preventScroll: true});
}
picker.addEventListener('click', attachPushTControls);
attachPushTControls();
</script>"""
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            + head + '<style>body{margin:0}[hidden]{display:none!important}</style></head><body>'
            + '<div class="page" id="page"></div>' + body.replace("__SPEC__", payload) + controls + '</body></html>\n')
    (root / "panel.html").write_text(page)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--study-report", type=Path, help="Update the literature comparison in the existing PushT study")
    args = ap.parse_args()
    summary = aggregate(args.run)
    if summary["pending"] and not args.allow_partial:
        raise SystemExit(f"waiting for {len(summary['pending'])} method/dataset combinations")
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    audit = args.run / "v5c_pacc_seed17_check.json"
    (args.run / "README.md").write_text(report(summary, json.loads(audit.read_text()) if audit.exists() else None))
    write_panel(args.run, summary)
    if args.study_report:
        update_study(args.study_report, summary)


if __name__ == "__main__":
    main()
