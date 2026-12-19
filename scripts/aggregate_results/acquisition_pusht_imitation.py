"""Matched target ablation with a separate descriptive forecast-error identity."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.aggregate_results.acquisition_pusht import paired, uncertainty
from scripts.aggregate_results import acquisition_pusht_transfer as T

ORIGIN = "acquisition_transfer_20261212"
ARMS = ["own", "imitation", "stochastic", "imitation_stochastic", "common"] + T.SIMPLE + [
    "masked", "own_swap", "imitation_swap", "A0", "A-empty", "A4", "A6"]
NAMES = {**T.DISPLAY, "own": "Observed future", "imitation": "Imitation",
         "stochastic": "Observed stochastic", "imitation_stochastic": "Imitation stochastic",
         "own_swap": "Observed, swapped", "imitation_swap": "Imitation, swapped"}
TESTS = [("own", "imitation"), ("stochastic", "imitation_stochastic")]
TESTS += [(a, b) for a in ("own", "imitation") for b in T.SIMPLE + [
    "masked", a+"_swap", "common", "A0", "A4", "A6"]]


def metric(i, r, idx, c, m, draws):
    means, horizons = {}, {}
    for key in ARMS:
        src = i if key.startswith("imitation") else r
        values = np.stack([x[c][m][key] for x in src])
        if values.shape != (3, 96, 2) or not np.isfinite(values).all():
            raise ValueError(key)
        means[key] = values[:, idx].mean((2, 3))
        horizons[key] = values.mean((0, 1)).tolist()
    tests = {a+" vs "+b: paired(means[a]-means[b], draws) for a,b in TESTS}
    return dict(means={k: x.mean() for k, x in means.items()},
                by_seed={k: x.mean(1).tolist() for k, x in means.items()}, horizons=horizons, paired=tests)


def describe(packs, idx, c, draws):
    rows = {}
    for key in packs[0][c]["identity"]:
        a = np.stack([x[c]["identity"][key] for x in packs])
        if a.shape != (3, 96, 2) or not np.isfinite(a).all():
            raise ValueError(key)
        rows[key] = paired(a[:, idx].mean((2, 3)), draws)
        rows[key]["horizons"] = a.mean((0, 1)).tolist()
        if key == "residual":
            rows[key]["max_absolute"] = np.abs(a).max()
    return rows


def read(root, v, draws, hardware_matched=False):
    packs, real, ledger = [], [], []
    for s, sel in zip(T.SEEDS, T.SELECTORS):
        path = root.parent / ORIGIN / v / f"transfer_{s}.json"
        r = json.loads(path.read_text())
        primary = root.parent / "acquisition_imitation_20261212" if hardware_matched else root
        name = f"imitation_{s}.json"
        p = json.loads((primary / v / name).read_text())
        keys = ("gpu", "torch")
        repeated = hardware_matched and any(r["fit"][k] != p["fit"][k] for k in keys)
        if repeated:
            initial = p["fit"]
            p = json.loads((root / v / name).read_text())
            for key in ("source", "core", "transfer_source", "origin", "train_sha256", "bases_sha256"):
                if p["fit"][key] != initial[key]:
                    raise ValueError(f"Hardware repeat changed {key}")
            if any(r["fit"][k] != p["fit"][k] for k in keys):
                raise ValueError(f"Hardware still differs for {v} seed {s}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != p["paired_sha256"]:
            raise ValueError("Paired transfer file changed")
        if r["families"] != p["families"] or r["validation_sha256"] != p["validation_sha256"]:
            raise ValueError("Incorrect development pairing")
        a,b = r["fit"],p["fit"]
        if a["seed"] != s or a["selector"]["seed"] != sel:
            raise ValueError("Mismatched seeds")
        for k in ("seed", "version", "origin", "core", "train_sha256", "bases_sha256"):
            if a[k] != b[k]:
                raise ValueError(k)
        for k in ("seed", "epochs", "trainable", "updates", "states_per_epoch", "reader_calls"):
            if a["selector"][k] != b["selector"][k]:
                raise ValueError(k)
        for k in ("reader_calls", "adapter_calls"):
            if a["costs"][k] != b["costs"][k]:
                raise ValueError(k)
        packs.append(p)
        real.append(r)
        ledger.append(dict(seed=s, selector=sel, repeated=repeated, hardware_match=a["gpu"]==b["gpu"],
                           torch_match=a["torch"]==b["torch"], observed=a, imitation=b))
    groups = np.asarray(packs[0]["families"])
    idx = np.stack([np.flatnonzero(groups == g) for g in sorted(set(groups))])
    if idx.shape != (32, 3) or any(p["families"] != groups.tolist() for p in packs):
        raise ValueError("Grouping failed")
    if len({p["fit"]["source"] for p in packs}) != 1:
        raise ValueError("Implementation changed across seeds")
    result = dict(ledger=ledger, max_reference_mismatch=max(
        x[c]["mse_agreement"] for c in T.CLOCKS for x in packs))
    for c in T.CLOCKS:
        item = {m: metric(packs, real, idx, c, m, draws) for m in ("mse", "raw_mse")}
        item["identity"] = describe(packs, idx, c, draws)
        np.testing.assert_allclose(item["mse"]["paired"]["own vs imitation"]["seed_diff"],
                                   item["identity"]["delta_real"]["seed_diff"], atol=5e-5, rtol=0.)
        result[c] = item
    return result


def run(root, hardware_matched=False):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    data = {v: read(root, v, draws, hardware_matched) for v in T.VERSIONS}
    title = "Hardware sensitivity of the PushT target comparison" if hardware_matched else "L2M-style full-forecast imitation on PushT"
    lines = ["# " + title, "",
             "[Design](protocol.md) · [Observed-future transfer](../acquisition_transfer_20261212/results.md) · [Machine-readable paired effects](summary.json)", ""]
    if hardware_matched:
        repeats = [f"{v} seed {e['seed']}" for v in T.VERSIONS for e in data[v]["ledger"] if e["repeated"]]
        lines.extend(["The [original comparison](../acquisition_imitation_20261212/results.md) remains primary. "
                      "Only imitation fits with a GPU or PyTorch mismatch incur new training costs. "
                      "These fits are " + ", ".join(repeats) + ". All other fits are reused.", ""])
    lines.extend(["This study isolates the full-forecast target inspired by Learning-to-Memorize. Both arms use the project's selector, frozen reader and exact dynamic program. Both are evaluated against observed futures.", "",
                  "## Sensitivity comparison" if hardware_matched else "## Primary comparison", "",
                  "Observed-trained minus imitation-trained greedy terminal MSE. Negative values favor observed-future training. Intervals crossing zero are inconclusive.", ""])
    for v in T.VERSIONS:
        x = data[v]["terminal"]["mse"]["paired"]["own vs imitation"]
        finding = "observed-future training favored" if x["hi"] < 0 else ("imitation favored" if x["lo"] > 0 else "inconclusive")
        lines.append(f"- {v} {uncertainty(x)}, {finding}.")
    lines.extend(["", "Scores average standardized feature MSE across +6 and +12 at each query. The control query is twenty steps earlier.", "",
                  "| Method | Clean | Distractors | Clean control | Distractor control |", "|---|---:|---:|---:|---:|"])
    for k in ARMS:
        cells = [data[v][c]["mse"]["means"][k] for c in T.CLOCKS for v in T.VERSIONS]
        lines.append("| "+NAMES.get(k,k)+" | "+" | ".join(f"{x:.6f}" for x in cells)+" |")
    for c in T.CLOCKS:
        lines.extend(["", "## "+c.title()+" paired differences", "",
                      "| First minus second | Clean [95% interval] | Distractors [95% interval] |", "|---|---:|---:|"])
        for a,b in TESTS:
            cells = [uncertainty(data[v][c]["mse"]["paired"][a+" vs "+b]) for v in T.VERSIONS]
            lines.append("| "+NAMES.get(a,a)+" − "+NAMES.get(b,b)+" | "+" | ".join(cells)+" |")
    lines.extend(["", "## Descriptive identity", "",
                  "R and I denote the greedy forecasts learned from observed futures and imitation, respectively. T is the frozen dense forecast, Y the observed future. The difference in observed MSE equals the difference in distance to T plus the cross term. Both losses and the cross term reuse the same two selected forecast tensors. This equality makes no assumption about whether T is the conditional mean.", "",
                  "| Quantity | Clean | Distractors | Clean control | Distractor control |", "|---|---:|---:|---:|---:|"])
    for k, name in [("real_to_reference", "MSE(R, T)"), ("imitation_to_reference", "MSE(I, T)"),
                    ("reference_to_target", "MSE(T, Y)"), ("delta_imitation", "Δ imitation"),
                    ("cross", "2〈R − I, T − Y〉"), ("delta_real", "Δ observed")]:
        cells = [uncertainty(data[v][c]["identity"][k]) for c in T.CLOCKS for v in T.VERSIONS]
        lines.append("| "+name+" | "+" | ".join(cells)+" |")
    residual = max(data[v][c]["identity"]["residual"]["max_absolute"] for c in T.CLOCKS for v in T.VERSIONS)
    lines.extend(["", f"Largest per-episode, per-horizon absolute residual was {residual:.3g}. The identity uses internally consistent forecasts and float64 reductions. Original scores use the transfer job's observed predictions. Small numerical differences are checked independently.", "",
                  "## Training and hardware audit", "",
                  "Calls count logical paired-horizon forecasts per fit. Each arm uses the same pair and recent counts. Imitation additionally forecasts the dense reference once per training episode. Selector updates replay the table without new predictor calls. Pretraining is shared. Timings include table generation and selector fitting, plus dense forecasting for imitation. They exclude file operations and numerical checks.", "",
                  "| Data | Seeds | Pair calls | Recent calls | Extra full calls | Updates | Observed s | Imitation s | Same GPU | Same PyTorch |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|---|"])
    for v in T.VERSIONS:
        for entry in data[v]["ledger"]:
            a,b = entry["observed"], entry["imitation"]
            x,y = a["costs"], b["costs"]
            ta = x["seconds"] + a["selector"]["seconds"]
            tb = y["seconds"] + y["reference_seconds"] + b["selector"]["seconds"]
            lines.append(f"| {v} | {entry['seed']} / {entry['selector']} | {x['adapter_calls']:,} | {x['reader_calls']:,} | {y['full_adapter_calls']:,} | {b['selector']['updates']:,} | {ta:.2f} | {tb:.2f} | {entry['hardware_match']} | {entry['torch_match']} |")
    lines.extend(["", "The verification pass adds a FIFO readout and current-context forecast for every training episode in both arms. Imitation also checks twenty directly decoded pairs and four full reference forecasts against its compact cost calculation per fit. The seed ledgers preserve timing, hardware and implementation hashes. Interpret unmatched hardware or PyTorch versions as residual implementation differences.", "",
                  "Both variants reuse the same 32 development families. Intervals use 20,000 paired family bootstrap draws conditional on the three fixed seed pairs and fixed donor swaps. No multiplicity adjustment, new simulator interactions or confirmation environments."])
    report = dict(datasets=data, reader_seeds=T.SEEDS, selector_seeds=T.SELECTORS, family_draws=len(draws))
    (root / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    (root / "results.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hardware-matched", action="store_true")
    args = parser.parse_args()
    run(args.out, args.hardware_matched)
