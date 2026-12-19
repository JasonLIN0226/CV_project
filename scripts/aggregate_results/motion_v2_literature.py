"""Aggregate Motion v2 literature runs and compare them with the registered validation controls."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("BM_REPO", Path(__file__).resolve().parents[2])).resolve()
DATA = ROOT / "results/motion_v2"
EVIDENCE = DATA / "step3_4_recovery1/terminal_evidence/repo/results/motion_v2/step3_4_recovery1/gpu"
RUN = ROOT / "runs/motion_v2_baselines_20261204"
SEEDS = (17, 29, 43)
INTERVALS = ("ordinary", "long_gap")
MANIFEST = {"ordinary": DATA / "v2_2/step1/data/dataset/manifest.json",
            "long_gap": DATA / "step3_4/cpu/data/dataset/manifest.json"}
# Method, label, policy budget, seed files written by the owning training task.
POLICIES = {
    "weaver_sparse": ("WEAVER-style sparse memory, stride 5", "two older frames", "weaver_sparse"),
    "pafu_kv": ("PaFu-KV, write-once", "two older frames", "pafu_kv"),
    "pafu_kv_repo": ("PaFu-KV, project rescoring variant", "two older frames", "pafu_kv_repo"),
    "pacc_recurrent": ("Compress to Remember, recurrent", "two learned slots", "pacc_recurrent"),
    "fm_dinov2_online": ("FrameMorrow, DINOv2, online", "two older frames", "fm_dinov2_online"),
    "fm_ijepa_online": ("FrameMorrow, I-JEPA, online", "two older frames", "fm_ijepa_online"),
    "pacc_full": ("Compress to Remember, full history", "full history", "pacc_full"),
    "fm_dinov2_published": ("FrameMorrow, DINOv2, full history", "full history", "fm_dinov2_published"),
    "fm_ijepa_published": ("FrameMorrow, I-JEPA, full history", "full history", "fm_ijepa_published"),
    "pacc_teacher_full": ("Compress to Remember, full-history teacher", "teacher full history", "pacc_teacher_full"),
    "pafu_teacher_top2": ("PaFu-KV, attention teacher", "privileged future", "pafu_kv"),
    "fm_dinov2_teacher_top2": ("FrameMorrow, DINOv2 teacher", "privileged future", "fm_dinov2_published"),
    "fm_ijepa_teacher_top2": ("FrameMorrow, I-JEPA teacher", "privileged future", "fm_ijepa_published"),
}
CONTROLS = {
    "baseline/attention": ("Attention", "two older frames"),
    "student/set/use_time_position": ("Our deletion-cost student", "two older frames"),
    "baseline/fifo": ("FIFO", "two older frames"),
    "reference/b": ("Two visible post-kick frames", "privileged cue"),
    "reference/posthoc_best": ("Best pair in hindsight", "privileged future"),
}


def aggregate(root, partial=False):
    result = {"reader_seeds": list(SEEDS), "validation_pairs_per_interval": 96, "intervals": {},
              "methods": {k: {"label": label, "memory": budget} for k, (label, budget, _) in POLICIES.items()},
              "jobs": {}, "missing": []}
    result["methods"].update({k: {"label": v[0], "memory": v[1]} for k, v in CONTROLS.items()})
    for interval in INTERVALS:
        old = EVIDENCE / "online" / interval
        records = [r for r in json.loads(MANIFEST[interval].read_text())["records"] if r["split"] == "validation"]
        episode_ids = [r["id"] for r in records]
        pair_ids = [r["pair"] for r in records[::2]]
        if (len(set(pair_ids)) != 96 or len(set(episode_ids)) != 192
                or any(a["sibling"] != b["id"] or a["pair"] != b["pair"]
                       for a, b in zip(records[::2], records[1::2], strict=True))):
            raise ValueError("malformed original validation cohort")
        position, success = {}, {}
        draws = np.load(old / "bootstrap_indices.npz")["indices"]
        for name in CONTROLS:
            path = old / "raw_losses" / (name.replace("/", "_") + ".npz")
            with np.load(path, allow_pickle=False) as data:
                if data["pair_ids"].tolist() != pair_ids:
                    raise ValueError(f"pair order mismatch at {path}")
                position[name] = data["position"]
                success[name] = float(data["success"].mean())
        for name, (_, _, owner) in POLICIES.items():
            pos, hits = [], []
            for seed in ([0] if name in ("weaver_sparse", "pacc_teacher_full") else SEEDS):
                raw = root / "torch/raw" / interval / f"{name}_seed{seed}.npz"
                receipt = root / "torch" / f"{owner}_seed{seed}.json"
                if not raw.is_file() or not receipt.is_file():
                    result["missing"].append([interval, name, seed])
                    continue
                run = json.loads(receipt.read_text())
                if run["reader_seeds"] != list(SEEDS) or run["method"] != owner or run["seed"] != seed:
                    raise ValueError(f"reader, method or seed mismatch at {receipt}")
                if run["info"]["verification"].get("step2") != 1232:
                    raise ValueError(f"original assets not verified at {receipt}")
                fit = run["info"].get(owner, {})
                if owner.startswith("fm_") and len(fit["held_out_listwise"]) != 10:
                    raise ValueError(f"incomplete FrameMorrow fit at {receipt}")
                if owner in ("pacc_full", "pacc_recurrent") and fit["steps"] != 3000:
                    raise ValueError(f"incomplete compressor fit at {receipt}")
                result["jobs"][receipt.name] = run["slurm_job_id"]
                with np.load(raw, allow_pickle=False) as data:
                    arr = data["position"]
                    if (data["episode_ids"].tolist() != episode_ids or arr.shape != (3, 96, 2, 2)
                            or not np.isfinite(arr).all() or data["feature"].shape != arr.shape
                            or not np.isfinite(data["feature"]).all()):
                        raise ValueError(f"invalid per-episode scores at {raw}")
                    if not name.startswith("pacc_"):
                        kept = data["kept"]
                        if (kept.shape != (192, 2) or (kept < 0).any() or (kept[:, 0] >= kept[:, 1]).any()
                                or (kept[:, 1] > np.array([r["query"] - 4 for r in records])).any()):
                            raise ValueError(f"invalid selected frames in {raw}")
                    for idx, h in enumerate((3, 6)):
                        if abs(float(arr[..., idx].mean()) - run["results"][interval][name][f"position_mse_+{h}"]) > 1e-10:
                            raise ValueError(f"raw losses disagree with {receipt}")
                    if name == "weaver_sparse":
                        latest = (np.asarray([r["query"] for r in records]) - 4) // 5 * 5
                        if not np.array_equal(data["kept"], np.column_stack((latest - 5, latest))):
                            raise ValueError(f"stride-5 choices differ from the original episode clock at {raw}")
                    pos.append(arr)
                    hits.append(data["success"])
            if len(pos) == (1 if name in ("weaver_sparse", "pacc_teacher_full") else 3):
                position[name] = np.stack(pos)
                success[name] = None if name.startswith("pacc_") else float(np.mean(hits))
        rows = {}
        attention = position["baseline/attention"].mean(axis=(0, 1, 3))
        for name, scores in position.items():
            pair_means = scores.mean(axis=(0, 1, 3))
            diff = pair_means - attention
            rows[name] = {"mse": pair_means.mean(axis=0).tolist(), "both_cues": success[name],
                          "per_reader": scores.mean(axis=(0, 2, 3)).tolist(),
                          "minus_attention": diff.mean(axis=0).tolist(),
                          "paired_ci95": np.quantile(diff[draws].mean(axis=1), [.025, .975], axis=0).T.tolist()}
        result["intervals"][interval] = rows
    if result["missing"] and not partial:
        raise ValueError(f"missing {len(result['missing'])} interval/method/seed outputs")
    return result


def markdown(summary, root):
    panel = os.path.relpath(ROOT / "runs/pusht_baselines_20261204/panel.html", root)
    rows = ["# Motion v2 literature baselines", "", f"[Open the results panel]({panel}#motion-v2)", "",
            "Prediction error is the mean squared error of decoded ball position. Each interval contains "
            "96 validation scene pairs (192 episodes). Every policy is scored by the same three frozen predictors "
            "(17, 29, 43) and decoder. Both horizons are in frames after the query. Lower is better.", "",
            "| Policy | Memory at selection | Ordinary +3 | Ordinary +6 | Long gap +3 | Long gap +6 |",
            "|---|---|---:|---:|---:|---:|"]
    for name, meta in summary["methods"].items():
        values = []
        for interval in INTERVALS:
            score = summary["intervals"][interval].get(name)
            values += [f"{v:.6f}" for v in score["mse"]] if score else ["pending", "pending"]
        rows.append("| " + " | ".join([meta["label"], meta["memory"], *values]) + " |")
    rows += ["", "## What the comparisons show", ""]
    online = [k for k in POLICIES if summary["methods"][k]["memory"] in ("two older frames", "two learned slots")]
    for interval, title in zip(INTERVALS, ("Ordinary gap", "Long gap"), strict=True):
        table = summary["intervals"][interval]
        names = [k for k in online if k in table]
        if names:
            best = min(names, key=lambda k: table[k]["mse"][0])
            v = table[best]
            lo, hi = v["paired_ci95"][0]
            rows.append(f"- On the {title.lower()}, {summary['methods'][best]['label']} has the lowest +3 error among the "
                        f"measured two-slot literature policies ({v['mse'][0]:.6f}). Project attention scores "
                        f"{table['baseline/attention']['mse'][0]:.6f} and our student {table['student/set/use_time_position']['mse'][0]:.6f}. "
                        f"The paired difference from attention is {v['minus_attention'][0]:+.6f} "
                        f"(95% interval [{lo:+.6f}, {hi:+.6f}]).")
        if "weaver_sparse" in table:
            rows.append(f"- On the {title.lower()}, WEAVER retained two visible post-kick frames in "
                        f"{int(round(table['weaver_sparse']['both_cues'] * 192))}/192 episodes.")
    rows += ["", "Intervals use the study’s 2,000 bootstrap resamples of whole scene pairs. Siblings, fitted selectors "
             "and readers are averaged within each pair. Intervals are pointwise and conditional on the fitted seeds. "
             "[Per-reader values and paired intervals](summary.json)", "",
             "## Implementation and provenance", "",
             "- WEAVER keeps the two most recent eligible frame indices divisible by five, with the global frame clock "
             "starting at zero. All selectors share the four recent frames. The published WEAVER model uses six sparse "
             "memory frames. This row tests its sampling rule at the project’s two-slot budget. "
             "[WEAVER, Table 2](https://arxiv.org/html/2606.13672v2)",
             "- PaFu-KV assigns each frame a score when it enters memory. The project rescoring variant updates candidate "
             "scores at eviction. Compress to Remember either maintains two learned slots online or compresses full "
             "history at the query. FrameMorrow uses DINOv2 or the project’s I-JEPA features to select frames. Its "
             "full-history variant uses the planned actions, and its online variant uses executed actions. Each teacher "
             "row uses future observations. [Motion evaluator](../../scripts/train_baselines/motion_v2.py)",
             "- The learned selectors use the 1,024 ordinary training episodes at seeds 17, 29 and 43. Each fit is scored "
             "under all three original readers. WEAVER has one deterministic selection per episode. The existing project "
             "controls come from the registered raw losses for job 17925. Compress to Remember trained for "
             "3,000 updates. Each of the 12 FrameMorrow fits trained for ten epochs and selected a checkpoint on "
             "held-out training pairs. [Torch fits and raw episode losses](torch/)",
             "- The Torch preparation job verified the 1,479-member archive and all registered assets. "
             "[Torch checksum receipt](torch_archive.json)",
             "- The GPU fits used FP32 with TF32 disabled. The November recipe enables PyTorch deterministic "
             "algorithms in warning mode. PyTorch reported nondeterministic attention backward kernels during "
             "the compressor and FrameMorrow fits. The table uses the measured Torch losses.",
             "- The full-history compressor teacher reads every eligible frame and the shared action plan. "
             "Its score measures the forecast that the two-slot compressor was trained to match."]
    historical = root / "burst_motion.json"
    if not historical.is_file():
        historical.write_bytes((RUN / "burst_motion.json").read_bytes())
    old = json.loads(historical.read_text())
    for interval in INTERVALS:
        rows_with_prior = [(k, v) for k, v in summary["intervals"][interval].items()
                           if "literature/" + k in old["motion_v2_literature"]["intervals"][interval]]
        if rows_with_prior:
            diff, policy, horizon = max(
                (abs(v["mse"][idx] - old["motion_v2_literature"]["intervals"][interval]["literature/" + k][f"+{h}"]), k, h)
                for k, v in rows_with_prior for idx, h in enumerate((3, 6)))
            rows.append(f"- For the {interval.replace('_', ' ')} interval, {len(rows_with_prior)} methods or teacher "
                        f"rows also have a November Burst result. The largest absolute Torch–Burst difference across "
                        f"both reported horizons is {diff:.6f} for {summary['methods'][policy]['label']} at +{horizon}. "
                        "[November measurements](burst_motion.json)")
    ledger = root / "slurm_accounting.json"
    if ledger.is_file():
        rows += ["", "All 24 Motion fits and both training-free evaluations completed on Torch. "
                 "[Slurm accounting](slurm_accounting.json) · [Torch sha256sum output](torch_sha256sum.txt)"]
    rows += ["", "The manifest task prefix `motion_v2.literature` stages the archive, encodes DINOv2, runs "
             "the selectors and regenerates this table. [Reproduction manifest](../../configs/reproduction.yaml)"]
    text = "\n".join(rows) + "\n"
    for filename in ("scripts/train_baselines/motion_v2.py", "configs/reproduction.yaml"):
        text = text.replace("../../" + filename, os.path.relpath(ROOT / filename, root))
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    out = aggregate(args.run, args.allow_partial)
    (args.run / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    (args.run / "README.md").write_text(markdown(out, args.run))


if __name__ == "__main__":
    main()
