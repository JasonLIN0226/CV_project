"""Analyze local matched continuations without opening raw observations or cue annotations."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from scripts.aggregate_results import acquisition_pusht_crossover as R
from scripts.prepare_data import acquisition_crossover_local as S

A = R.A
METRICS = ("terminal", "early", "mixed", "stochastic")


def guard(event, params):
    A.block_private(event, params)
    if event == "open" and isinstance(params[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(params[0]))
        if (p.name == "observation_index.json" or p.name.startswith("cog_evaluation")
                or any(k in p.parts for k in ("observations", "evaluation_only"))):
            raise PermissionError("Forecast-only development report")


def read(file):
    return json.loads(file.read_text())


def calculate(packs, groups, draws):
    families = np.asarray(groups)
    ids = np.stack([np.flatnonzero(families == g) for g in sorted(set(groups))])
    if ids.shape != (32, 3) or not all(g.startswith("cog_validation_") for g in groups):
        raise ValueError("Require 32 development families with three siblings")
    if any(p["families"] != groups for p in packs):
        raise ValueError("Unpaired family order")
    results = {}
    for metric in METRICS:
        values = {}
        for arm in R.ARMS:
            x = np.array([p["scores"][arm][metric] for p in packs])
            if x.shape != (len(packs), 96) or not np.isfinite(x).all() or (x < 0).any():
                raise ValueError("Invalid development MSE")
            values[arm] = x[:, ids].mean(2)
        results[metric] = R.contrasts(values, draws)
    terminal = results["terminal"]
    gates = dict(gain=terminal["cells"]["terminal_mixed"]["gain"]["lo"] > 0,
                 feedback=terminal["effects"]["feedback_final"]["lo"] > 0,
                 interaction=terminal["effects"]["interaction"]["hi"] < 0)
    return dict(results=results, criteria={k: bool(v) for k, v in gates.items()}, transfer=all(gates.values()))


def aggregate(out, device, seeds, version, draws):
    root = S.DATA / R.X.T.SOURCE / version
    groups = read(root / "groups.json")
    q = A.load(root / "validation.pt", "cpu")["q"].numpy()
    packs = []
    for seed in seeds:
        report = out / version / f"crossover_{seed}.json"
        pack = read(report)
        path = S.DATA / device / version / f"reader_{seed}"
        R.validate(pack, version, seed, path)
        sig = pack["fit"]["signature"]
        frozen = read(out.parents[1] / R.X.W.TRANSFER / version / f"transfer_{seed}.json")
        if (sig["gpu"] != device or sig["origin"] != frozen["fit"]["origin"]
                or sig["frozen"] != frozen["fit"]["checkpoints"] or frozen["families"] != groups
                or pack["development"]["input_sha256"] != frozen["validation_sha256"]
                or A.sha(root / "validation.pt") != frozen["validation_sha256"]):
            raise ValueError("Changed hardware, weights or development split")
        for arm in R.ARMS:
            receipt = read(path / f"{arm}.json")
            if receipt["signature"] != sig or receipt["entry"] != pack["fit"]["arms"][arm]:
                raise ValueError("Arm receipt mismatch")
            idx = np.asarray(pack["scores"][arm]["kept"])
            if idx.shape != (96, 2) or not ((idx[:, 0] >= 0) & (idx[:, 0] < idx[:, 1])
                                           & (idx[:, 1] <= q-A.R)).all():
                raise ValueError("Invalid deployed pair")
        if packs:
            ref = packs[0]["fit"]["signature"]
            if (any(sig[key] != ref[key] for key in ("gpu", "host", "torch", "code", "train"))
                    or packs[0]["development"] != pack["development"]):
                raise ValueError("Hardware, preprocessing or implementation mismatch")
        packs.append(pack)
    return dict(**calculate(packs, groups, draws), fits=[p["fit"] for p in packs],
                deployment_changes=[{k: s["factorized_changes"] for k, s in p["scores"].items()} for p in packs])


def render(report, filename):
    pairs = ", ".join(f"({s}, {A.SEEDS[s]})" for s in report["seeds"])
    lines = ["# Matched local PushT continuations", "",
             f"[Design](../protocol.md) · [All paired effects, seeds and costs]({filename})", "",
             f"Development only. Local training device `{report['device']}`. Frozen world-model and selector seeds {pairs}. "
             "The reported contrasts use the same 32 families in both renderings, analyzed separately. "
             "All three siblings and the listed seeds stay together in each of 20,000 paired family bootstrap draws. "
             "The 95% intervals condition on those fits and are unadjusted.", "",
             "Lower standardized +6 and +12 MSE is better. Positive CE − DP favors exact DP. Positive start − DP "
             "indicates improvement over the unchanged supervised start. Mixed weights the final query and the mean of "
             "all earlier queries equally. This report uses no annotated cue positions and includes no cluster-trained continuations.", ""]
    for version, desc in (("v5b", "Clean"), ("v5c", "Distractors")):
        data = report["data"][version]
        m = data["results"]
        t = m["terminal"]
        lines += [f"## {desc}", "",
                  "All three transfer criteria passed." if data["transfer"] else "The joint transfer criterion failed.",
                  "", "| Start | Feedback | Start | CE | DP | CE − DP [95%] | Start − DP [95%] | Start − CE [95%] |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for a, b in R.CELLS:
            key = a+"_"+b
            values = [f"{t['means'][k]:.6f}" for k in (a+"_B0", key+"_CE", key+"_DP")]
            values += [R.uncertainty(t["cells"][key][k]) for k in ("gain", "B0_DP", "B0_CE")]
            lines.append("| "+" | ".join([a, b]+values)+" |")
        lines += ["", "### Changes in the DP advantage from final to mixed", "",
                  "| Contrast | Final | Early | Mixed |", "|---|---:|---:|---:|"]
        for k, title in R.EFFECTS.items():
            lines.append("| "+title+" | "+" | ".join(R.uncertainty(m[z]["effects"][k]) for z in METRICS[:3])+" |")
        lines += ["", "### Combined and earlier losses", "",
                  "| Start | Feedback | Mixed CE − DP | Mixed start − DP | Early CE − DP |", "|---|---|---:|---:|---:|"]
        for a, b in R.CELLS:
            key = a+"_"+b
            values = [R.uncertainty(m[z]["cells"][key][c]) for z, c in
                      (("mixed", "gain"), ("mixed", "B0_DP"), ("early", "gain"))]
            lines.append("| "+" | ".join([a, b]+values)+" |")
        lines += ["", "Terminal warm DP minus cold DP on final MSE was "+R.uncertainty(t["warm_minus_cold"])+
                  ". Both used 1,350 DP steps. Warm DP received additional supervised pretraining.", "",
                  "### Scores and training costs", "",
                  "| Arm | Final | Early | Mixed | Stochastic final | Updates | Mean seconds |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in R.ARMS:
            fits = [f["arms"][arm] for f in data["fits"]]
            vals = [f"{m[k]['means'][arm]:.6f}" for k in METRICS]
            counts = sorted(set(str(f["updates"]) for f in fits))
            lines.append("| "+" | ".join([arm]+vals+[", ".join(counts), f"{np.mean([e['seconds'] for e in fits]):.1f}"])+" |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seeds", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    sys.addaudithook(guard)
    out = S.ROOT / "runs" / S.LOCAL / args.device
    suffix = {1: "_first", 2: "_interim", 3: ""}[args.seeds]
    json_path, text_path = out / f"summary{suffix}.json", out / f"results{suffix}.md"
    if json_path.exists() or text_path.exists():
        raise FileExistsError(json_path)
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    seeds = list(A.SEEDS)[:args.seeds]
    data = {v: aggregate(out, args.device, seeds, v, draws) for v in ("v5b", "v5c")}
    for fits in zip(*(x["fits"] for x in data.values())):
        one, two = (f["signature"] for f in fits)
        if any(one[k] != two[k] for k in ("gpu", "host", "torch", "code", "seed", "selector")):
            raise ValueError("Cannot combine unmatched hardware or code")
    result = dict(data=data, seeds=seeds, device=args.device, bootstrap=65433, draws=len(draws))
    report = render(result, json_path.name)
    R.X.write_json(json_path, result)
    text_path.write_text(report)
    print(report)
