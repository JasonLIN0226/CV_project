"""Pair trained A6 policies on the original development families only."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts.aggregate_results import acquisition_pusht_crossover as H
from scripts.train_scorer import acquisition_learned as L
from scripts.train_scorer import acquisition_learned_pafu as P
from scripts.train_scorer import acquisition_learned_targets as T

A, X = L.A, L.X
METRICS = ("terminal", "early", "mixed")
FOCUS = "terminal_mixed_DP"
COLD = "cold_mixed_DP"
NAMES = {"v5b": "Clean", "v5c": "Distractors"}


def load(args, v, seed, groups, q):
    folder = args.work / L.CROSS / v / f"reader_{seed}"
    old = json.loads((args.out.parent / L.CROSS / v / f"crossover_{seed}.json").read_text())
    H.validate(old, v, seed, folder)
    if old["families"] != groups or old["fit"] != json.loads((folder / "fit.json").read_text()):
        raise ValueError("Changed original B2b fit")
    source = old["fit"]["signature"]
    if source["gpu"] != "NVIDIA H200" or len(groups) != 96:
        raise ValueError("Expected original B2b H200 panel")
    scores, logs = dict(old["scores"]), dict(old["fit"]["arms"])
    for records in scores, logs:
        records["cold_terminal_DP"] = records.pop("cold_DP")
    meta = dict(archive=old["fit"])
    for name, expected in (("pafu", P.ARMS), ("targets", T.ARMS)):
        if args.scope not in ("all", name):
            continue
        cell = json.loads((args.out / v / f"{name}_{seed}.json").read_text())
        fit = cell["fit"]
        sig = fit["signature"]
        if (old["development"] != cell["development"] or groups != cell["families"] or
                (v, seed, A.SEEDS[seed], name) != (sig["version"], sig["seed"], sig["selector"], sig["arm"])
                or set(cell["scores"]) != set(expected) or set(fit["arms"]) != set(expected)
                or sig["torch"] != source["torch"] or sig["world"] != source["origin"]
                or sig["basis"] != source["train"]["basis_sha256"] or sig["train"] != source["train"]["input_sha256"]
                or sig["protocol"] != A.sha(args.out / "protocol.md") or sig["crossover"] != A.sha(folder / "fit.json")):
            raise ValueError("Inconsistent data, protocol, environment or fits")
        base = args.work / args.out.name / v / f"reader_{seed}" / name
        if fit != json.loads((base / "fit.json").read_text()):
            raise ValueError("Fit metadata changed")
        for arm in expected:
            entry = fit["arms"][arm]
            if entry["sha256"] != A.sha(base / (arm+".pt")) or entry["seconds"] <= 0:
                raise ValueError("Invalid timing or checkpoint")
            if name == "targets":
                start = arm.split("_")[0]
                ref = fit["arms"][COLD]["initial_sha256"] if start == "cold" else logs[start+"_B0"]["sha256"]
                if (sig["device"] != source["gpu"] or entry["initial_sha256"] != ref
                        or entry["actual_mac"] != logs[FOCUS]["actual_mac"] or entry["updates"] != 1350
                        or fit["imitation"]["pairs"] != old["fit"]["training_tables"]["pairs"]
                        or fit["imitation"]["full_reference_calls"] != source["train"]["queries"]):
                    raise ValueError("Inconsistent DP comparison")
        if name == "pafu":
            if (sig["device"] != "cpu" or fit["teacher"]["sha256"] != A.sha(base / "auxiliary.pt")
                    or fit["teacher"]["updates"] != 5400 or fit["arms"]["pafu_write"]["updates"] != 1000
                    or fit["arms"]["pafu_rescore"]["updates"] != 100):
                raise ValueError("Changed auxiliary teacher or PaFu training")
        meta[name] = fit
        scores.update(cell["scores"])
        logs.update(fit["arms"])
    for score in scores.values():
        kept = np.asarray(score["kept"])
        if kept.shape != (96, 2) or not ((kept[:, 0] >= 0) & (kept[:, 0] < kept[:, 1])
                                         & (kept[:, 1] <= q-A.R)).all():
            raise ValueError("Invalid greedy pair")
        np.testing.assert_allclose(score["mixed"], np.mean([score["terminal"], score["early"]], 0),
                                   rtol=1e-6, atol=1e-6)
    return scores, logs, meta


def compare(packs, ids, draws):
    names = sorted(packs[0][0])
    policies = [k for k in names if k.endswith("_DP")]
    controls = [k for k in names if k not in policies]
    means, per_seed, contrasts = {}, {}, {}
    for metric in METRICS+("stochastic",):
        scores = {}
        for k in names:
            if k in P.ARMS and metric == "stochastic":
                continue
            a = np.asarray([row[k][metric] for row, _, _ in packs])
            if a.shape != (len(packs), 96) or not np.isfinite(a).all():
                raise ValueError("Invalid scores")
            scores[k] = a[:, ids].mean(2)
        means[metric] = {k: float(s.mean()) for k, s in scores.items()}
        per_seed[metric] = {k: s.mean(1).tolist() for k, s in scores.items()}
        contrasts[metric] = {k: {c: H.paired(scores[k]-scores[c], draws) for c in controls if c in scores}
                             for k in policies}
    budget = {k: dict(seconds=np.mean([pack[1][k]["seconds"] for pack in packs]),
                      updates=sorted(set(pack[1][k]["updates"] for pack in packs))) for k in names}
    return dict(means=means, per_seed=per_seed, controls=controls, contrasts=contrasts, budget=budget,
                fits=[meta for _, _, meta in packs])


def interval(x):
    return f"{x['diff']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}]"


def table(panel, v, lines):
    means, contrasts = panel["means"], panel["contrasts"]
    lines.extend(["## "+NAMES[v], ""])
    if COLD in means["mixed"]:
        lines.extend(["### Same-start target swaps", "",
                      "Both methods optimize the selector’s exact expected cost. Each row uses the same initial tensors. "
                      "Positive differences favor full-prefix forecast imitation.", "",
                      "| Start | Training | Observed | Imitation | Observed − imitation [95%] |",
                      "|---|---|---:|---:|---:|"])
        for start in T.STARTS:
            for objective in X.OBJECTIVES:
                k = f"{start}_{objective}_DP"
                c = f"{start}_{objective}_imitate"
                values = means[objective]
                lines.append(f"| {start} | {objective} | {values[k]:.5f} | {values[c]:.5f} | "
                             f"{interval(contrasts[objective][k][c])} |")
        lines.append("")
    lines.extend(["### Mixed error versus every trained control", "",
                  "The reference is the terminal-supervised start followed by mixed observed-future DP. "
                  "Negative differences favor that policy. The comparison spans different training budgets.", "",
                  "| Control | Mixed MSE | Reference − control [95%] |",
                  "|---|---:|---:|", f"| Reference | {means['mixed'][FOCUS]:.5f} | — |"])
    for key in sorted(panel["controls"], key=means["mixed"].get):
        lines.append(f"| {key} | {means['mixed'][key]:.5f} | {interval(contrasts['mixed'][FOCUS][key])} |")
    lines.extend(["", "### Last-checkpoint scores and fitting cost", "",
                  "Updates and mean seconds cover the indicated phase. Add B0 where applicable. "
                  "Stochastic scores use temperature one. PaFu-KV deploys deterministically.", "",
                  "| Arm | Greedy final | Earlier | Mixed | Stochastic final | Updates | Seconds |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for k, entry in panel["budget"].items():
        values = " | ".join(f"{means[m][k]:.5f}" for m in METRICS)
        alt = f"{means['stochastic'][k]:.5f}" if k in means["stochastic"] else "—"
        steps = ", ".join(map(str, entry["updates"]))
        lines.append(f"| {k} | {values} | {alt} | {steps} | {entry['seconds']:.1f} |")
    lines.append("")
    if "pafu" in panel["fits"][0]:
        duration = np.mean([x["pafu"]["teacher"]["seconds"] for x in panel["fits"]])
        lines.extend([f"Each auxiliary attention model added 5,400 CPU updates ({duration:.1f} seconds on average), "
                      "shared by both students. The write-once student kept two extra float32 scores. "
                      "The other student rescored the three items at overflow.", ""])
    pair = panel["fits"][0]["archive"]["training_tables"]
    lines.extend([f"The common all-clock forecast table contains {pair['pairs']:,} pairs. "
                  f"Full-prefix imitation additionally uses {pair['queries']:,} dense forecasts. "
                  "Table and verification costs are recorded separately in the fit receipts.", ""])


def report(args):
    sys.addaudithook(A.block_private)
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    data, first = {}, None
    seeds = list(A.SEEDS)[:args.seeds]
    for v in NAMES:
        root = args.work / X.T.SOURCE / v
        groups = json.loads((root / "groups.json").read_text())
        ids = np.stack([np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))])
        if ids.shape != (32, 3) or (first is not None and first != groups):
            raise ValueError("Rendering or family disagreement")
        first = groups
        stamp = json.loads((args.out.parent / L.CROSS / v / "validation_clocks.json").read_text())
        if stamp["input_sha256"] != A.sha(root / "validation.pt"):
            raise ValueError("Changed development split")
        q = A.load(root / "validation.pt", "cpu")["q"].numpy()
        packs = [load(args, v, s, groups, q) for s in seeds]
        data[v] = compare(packs, ids, draws)
    complete = args.seeds == 3 and args.scope == "all"
    suffix = "" if complete else f"_{args.scope}_{args.seeds}"
    title = "Paired learned policies" if complete else "Interim learned-policy comparison"
    lines = ["# "+title+" on frozen PushT A6", "",
             f"[Protocol](protocol.md) · [Per-seed scores and paired contrasts](summary{suffix}.json)", "",
             f"Scope `{args.scope}` includes {len(seeds)} seed pair(s), with world-model seeds {seeds}. "
             "Each estimate averages three siblings and the fitted seeds within each of 32 reused development families. "
             "The paired 95% intervals use 20,000 family bootstrap draws and condition on these fits. "
             "They are unadjusted across explorations.", ""]
    decision = None
    if complete:
        primary = data["v5c"]["contrasts"]["mixed"]
        delta = primary[COLD]["cold_mixed_imitate"]
        wins = [k for k, x in primary[FOCUS].items() if x["hi"] < 0]
        losses = [k for k, x in primary[FOCUS].items() if x["lo"] > 0]
        unresolved = [k for k in primary[FOCUS] if k not in wins+losses]
        verdict = "favors observed futures" if delta["hi"] < 0 else (
            "favors imitation" if delta["lo"] > 0 else "is inconclusive")
        decision = dict(cold_target=delta, wins=wins, losses=losses, unresolved=unresolved,
                        sweep=len(wins) == len(primary[FOCUS]))
        lines.extend([f"On distractors, the cold mixed target contrast {verdict} at {interval(delta)}. "
                      f"After terminal supervision, mixed observed-future DP beats {len(wins)} of "
                      f"{len(primary[FOCUS])} trained control configurations by the stated interval rule. "
                      f"{len(losses)} favor the control and {len(unresolved)} remain unresolved.", ""])
    lines.extend(["MSE averages +6 and +12 standardized feature forecasts. Mixed weights the final query and the "
                  "mean earlier query equally. All methods have four recent frames and two historical slots. "
                  "B0 is the unchanged supervised start. CE and DP continue it with fixed-survivor labels "
                  "and exact policy optimization respectively. The first component of a row name identifies "
                  "the start and the second gives training feedback. Cold means random initialization.", "",
                  "The imitation target uses the L2M idea of matching the dense forecast. Both PaFu-KV variants "
                  "use a separate training-only attention model because A6 pools by mean and maximum. "
                  "These are project adaptations. The panel concerns forecasting on existing logs. "
                  "Physical success and generalization require separate evaluation.", ""])
    for v in ("v5c", "v5b"):
        table(data[v], v, lines)
    file = args.out / f"summary{suffix}.json"
    md = args.out / f"results{suffix}.md"
    if file.exists() or md.exists():
        raise FileExistsError(file)
    X.write_json(file, dict(data=data, primary=decision, scope=args.scope, seed_pairs=[(s, A.SEEDS[s]) for s in seeds],
                            bootstrap=65433, draws=len(draws), job=os.environ["SLURM_JOB_ID"]))
    md.write_text("\n".join(lines))
    print(md, decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--scope", choices=("all", "pafu", "targets"), default="all")
    parser.add_argument("--seeds", type=int, choices=(1, 2, 3), default=3)
    report(parser.parse_args())
