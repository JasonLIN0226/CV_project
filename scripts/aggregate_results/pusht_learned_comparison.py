"""Read only completed PushT archives and pair learned policies by physical family."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[2] / "runs"
SEEDS = (17, 29, 43)
SELECTORS = {
    "full_history_imitation": "L2M-style output imitation",
    "pafu_kv_aux": "PaFu-KV, write-once",
    "pafu_kv_repo_aux": "PaFu-KV, project rescoring",
    "aux_attention": "Trained auxiliary attention",
    "fm_ijepa_online": "FrameMorrow, I-JEPA",
    "fm_dinov2_online": "FrameMorrow, DINOv2",
}
METHODS = {**SELECTORS, "pacc_recurrent": "Compress to Remember, synthetic slots",
           "supervised": "Observed-future supervised", "one_round": "B5, one improvement",
           "B0": "B0, supervised initialization", "B3": "B3, exact DP"}
IDS = [f"cog_validation_{i:03}_s{j}" for i in range(32) for j in range(3)]
FAMILIES = [i.rsplit("_", 1)[0] for i in IDS]


def read(path):
    return json.loads(path.read_text())


def check(ok, context):
    if not ok:
        raise ValueError(f"Unmatched receipt: {context}")


def reorder(ids, groups, arr):
    check(len(ids) == len(IDS) and set(ids) == set(IDS), "validation episodes")
    take = [ids.index(k) for k in IDS]
    if groups is not None:
        np.testing.assert_array_equal(np.asarray(groups)[take], FAMILIES)
    a = np.asarray(arr, dtype=float)
    check(a.shape == (96,) and np.isfinite(a).all() and (a >= 0).all(), "MSE")
    return a[take]


def horizons(ep, scores):
    a = np.column_stack([ep["h6_mse"], ep["h12_mse"]])
    np.testing.assert_allclose(a.mean(0), [scores[f"h{h}"]["mse"] for h in (6, 12)], atol=1e-6, rtol=2e-5)
    if "kept" in ep:
        check(len(ep["kept"]) == 96 and all(len(set(v)) == 2 for v in ep["kept"]), "two slots")
    return reorder(ep["id"], ep.get("family_id"), a.mean(1))


def extract(variant, seed, with_dp, reference=RUNS / "optimization_pusht_20261212"):
    base = RUNS / "pusht_baselines_20261204" / variant / f"seed_{seed}"
    prefix = RUNS / "matched_targets_20261210/pusht" / variant / f"seed_{seed}"
    root = reference / variant / f"reader_{seed}" / f"actor_{seed}"
    fit, original = read(prefix / "training.json"), read(base / "controls.json")
    sha = original["predictor_sha256"]
    check(fit["complete"] and fit["supervision"] == "full_history" and
          fit["counts"] == {"train_episodes": 2880, "validation_episodes": 96}, prefix)
    check(original["seed"] == seed and original["version"] == variant and
          original["corpus"] == fit["data"], base)
    scores = {"supervised": horizons(original["episodes_by_method"]["deletion_cost"],
                                      original["scores"]["deletion_cost"])}
    receipts = {}
    for name in (*SELECTORS, "pacc_recurrent"):
        rec = read(base / f"{name}.json")
        check((rec["method"], rec["version"], rec["seed"], rec["validation_episodes"],
               rec["predictor_sha256"], rec["corpus"]) == (name, variant, seed, 96, sha, fit["data"]), name)
        scores[name] = horizons(rec["episodes"], rec["scores"])
        receipts[name] = {k: rec.get(k) for k in ("slurm_job", "device", "torch", "gpu")}
    imitation = read(prefix / "episodes.json")
    check(imitation["predictor_sha256"] == sha and imitation["supervision"] == "full_history", prefix)
    np.testing.assert_allclose(scores["full_history_imitation"],
                               horizons(imitation["deletion_cost"], read(base / "full_history_imitation.json")["scores"]),
                               rtol=2e-5, atol=1e-6)
    warm = read(root / "warm_terminal.json")
    one = read(root / "objective_terminal_current_risk.json")
    for rec in (warm, one):
        check((rec["variant"], rec["reader"], rec["actor"], rec["reader_sha256"], rec["train"],
               rec["validation"]) == (variant, seed, seed, sha, 2880, 96), root)
    check(warm["complete"] and warm["objective"] == "terminal" and
          (one["feedback"], one["continuation"], one["objective"], one["teacher"]) ==
          ("terminal", "current", "risk", warm["sha256"]), root)
    scores["one_round"] = reorder(one["ids"], one["families"], np.asarray(one["values"])[:, 1, 0])
    receipts.update(reader_sha256=sha, warm_job=warm["job"], warm_updates=warm["updates"],
                    one_round_job=one["job"], one_round_updates=one["updates"])
    if with_dp:
        dp = read(root / "B3_terminal.json")
        meta = dp["metadata"]
        check(dp["complete"] and len(dp["history"]) == 31 and
              (dp["variant"], dp["reader"], dp["actor"], dp["reader_sha256"], dp["train"],
               dp["validation"], meta["teacher"], meta["arm"], meta["objective"]) ==
              (variant, seed, seed, sha, 2880, 96, warm["sha256"], "B3", "terminal"), root)
        for name, x in [("B0", dp["history"][0]["episodes"]), ("B3", dp["final"])]:
            y = np.asarray(x)[:, dp["evaluation"].index("greedy"), dp["columns"].index("terminal")]
            scores[name] = reorder(dp["ids"], dp["family"], y)
        receipts["B3"] = {k: dp[k] for k in ("job", "torch", "gpu", "updates")}
    return scores, receipts


def compare(data, seeds, actor, draws, lines):
    names = list(SELECTORS) + ["pacc_recurrent", "supervised", "one_round"]
    if actor == "B3":
        names += ["B0", "B3"]
    arrays = {k: np.stack([data[s][k] for s in seeds]).reshape(len(seeds), 32, 3) for k in names}
    family = {k: a.mean((0, 2)) for k, a in arrays.items()}
    lines.extend([f"### {METHODS[actor]} · paired seeds {', '.join(map(str, seeds))}", "",
                  f"| Method | Terminal MSE | {actor} minus method [95%] |", "|---|---:|---:|"])
    summary = {}
    for k in [actor] + [n for n in names if n != actor]:
        d = family[actor] - family[k]
        lo, hi = np.quantile(d[draws].mean(1), [.025, .975])
        delta = "—" if actor == k else f"{d.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]"
        lines.append(f"| {METHODS[k]} | {family[k].mean():.5f} | {delta} |")
        summary[k] = dict(mse=float(family[k].mean()), by_seed=arrays[k].mean((1, 2)).tolist(),
                          by_family=family[k].tolist(), delta=float(d.mean()), ci95=[float(lo), float(hi)])
    lines.append("")
    return dict(seeds=seeds, actor=actor, methods=summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("interim", "full"))
    ap.add_argument("--reference", type=Path, default=RUNS / "optimization_pusht_20261212")
    ap.add_argument("--destination", type=Path, default=RUNS / "pusht_learned_comparison_20261212")
    args = ap.parse_args()
    stage = args.stage
    pairs = SEEDS if stage == "full" else SEEDS[:2]
    out = args.destination / stage
    out.mkdir(parents=True, exist_ok=True)
    protocol = os.path.relpath(RUNS / "pusht_learned_comparison_20261212/protocol.md", out)
    lines = [f"# PushT learned policies · {stage}", "",
             "Terminal forecast MSE averages +6 and +12 equally. Lower is better. Negative differences favor "
             "the named policy. These are development forecasts. Robot success was never scored here.", "",
             "The original frozen predictor, two historical slots, four recent frames and 96 episodes agree. "
             "Intervals pair 32 families after averaging siblings and matched seeds. They are exploratory, "
             "conditional on the fitted seeds, and unadjusted for multiple comparisons. B3 pays for B0 "
             "pretraining plus 1,350 updates. Hardware and training costs vary. The imitation row uses a "
             f"matched target adaptation. The compressor writes synthetic items. [Protocol]({protocol})", ""]
    if stage == "interim":
        lines += ["B3 is incomplete. Only pairs 17 and 29 enter its interim comparison. "
                  "The three-pair rows below use other algorithms.", ""]
    report = dict(job=os.environ.get("SLURM_JOB_ID"), stage=stage, reference=args.reference.name,
                  families=FAMILIES[::3], variants={})
    draws = np.random.default_rng(20261212).integers(0, 32, (20000, 32))
    for variant, title in [("v5b", "Clean"), ("v5c", "Distractors")]:
        lines.extend([f"## {title}", ""])
        data, receipts = {}, {}
        for seed in SEEDS:
            data[seed], receipts[seed] = extract(variant, seed, seed in pairs, args.reference)
        panels = {"B3": compare(data, pairs, "B3", draws, lines),
                  "B3_first": compare(data, (17,), "B3", draws, lines),
                  "supervised": compare(data, SEEDS, "supervised", draws, lines),
                  "one_round": compare(data, SEEDS, "one_round", draws, lines)}
        report["variants"][variant] = dict(receipts=receipts, panels=panels)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
