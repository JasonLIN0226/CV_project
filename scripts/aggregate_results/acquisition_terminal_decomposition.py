"""Replay the H200 mixed-training target swaps on CPU at the final PushT query."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_mac_identity as D
from scripts.aggregate_results import check_pusht_panels_20261213 as H

M, A, S, X = D.R, D.A, D.S, D.X
I = M.T.H.I
STARTS = {"cold": "Random", "terminal": "Final-supervised", "mixed": "Mixed-supervised"}
TERMS = ("delta_real", "delta_imitation", "cross")
TOL = 5e-5


def sources(version, seed, meta, q):
    checked = H.learned_fit(version, seed, "all", meta)
    files = dict(archive=H.BASE/version/f"crossover_{seed}.json",
                 targets=H.LEARNED/version/f"targets_{seed}.json",
                 transfer=H.RUNS/X.W.TRANSFER/version/f"transfer_{seed}.json")
    old, targets, transfer = (H.read(path) for path in files.values())
    sig, ref = meta["targets"]["signature"], meta["archive"]["signature"]
    code = [M.T.H.__file__, *M.T.H.sources(), S.ROOT/"scripts/train_scorer/acquisition_learned.py"]
    H.check(sig["code"] == {str(Path(f).resolve().relative_to(S.ROOT)): H.digest(Path(f)) for f in code},
            "H200 target code")
    H.check(transfer["fit"]["origin"] == ref["origin"] and transfer["fit"]["checkpoints"] == ref["frozen"]
            and transfer["validation_sha256"] == old["development"]["input_sha256"]
            and transfer["families"] == H.FAMILIES and transfer["terminal"]["clocks"] == q.tolist(),
            "full-history development reference")
    H.check(old["fit"] == meta["archive"] and targets["fit"] == meta["targets"], "matched fit metadata")
    scores = {**old["scores"], **targets["scores"]}
    keys = [f"{s}_mixed_{k}" for s in STARTS for k in ("DP", "imitate")]
    M.verify_scores({k: scores[k] for k in keys}, q.numpy())
    for k in keys:
        H.close(scores[k]["terminal"], checked[k][0], k, 0.)
    arms = {**old["fit"]["arms"], **targets["fit"]["arms"]}
    for s in STARTS:
        H.check(arms[s+"_mixed_DP"]["initial_sha256"] == arms[s+"_mixed_imitate"]["initial_sha256"],
                s+" matched starts")
    audit = dict(seed=seed, selector=H.SEEDS[seed], hashes={k: H.digest(v) for k, v in files.items()},
                 world_sha256=ref["origin"]["reader.pt"],
                 selector_receipts={k: arms[k]["sha256"] for k in keys})
    return scores, transfer["terminal"]["mse"]["A6"], audit


def decompose(r, i, t, val, b):
    basis, offset = b["basis"].double(), b["offset"].double()
    decoded = [x.double() @ basis.T + offset for x in (r, i, t)]
    y = val["target"].double()
    vals = I.identity(*decoded, y)
    residual = float(vals.pop("residual").abs().max())
    vals["real_to_target"], vals["imitation_to_target"] = [(x-y).square().mean(-1) for x in decoded[:2]]
    vals["forecast_distance"] = (decoded[0]-decoded[1]).square().mean(-1)
    projected, _ = D.identity(r, i, t, val["y"], val["squared"], b["gram"].double(), basis)
    H.check(projected.keys() == vals.keys(), "identity terms")
    for key, value in vals.items():
        torch.testing.assert_close(value, projected[key], rtol=0, atol=TOL)
    gram_error = max(float((v-projected[k]).abs().max()) for k, v in vals.items())
    return {k: v.numpy() for k, v in vals.items()}, residual, gram_error


def check_error(replayed, recorded, key):
    x, y = np.asarray(replayed), np.asarray(recorded)
    H.check(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), key)
    H.close(x, y, key, TOL)
    return float(np.abs(x-y).max())


@torch.no_grad()
def replay(version, seed, meta, root, val, b):
    q = val["q"]
    scores, dense_mse, audit = sources(version, seed, meta, q)
    (base, adapter), origin = X.T.restore(root, seed, "cpu")
    H.check(origin["checkpoint_sha256"] == meta["archive"]["signature"]["origin"]
            and origin["inputs"] == meta["targets"]["signature"]["train"]
            and origin["bases"] == meta["targets"]["signature"]["basis"], "staged world model")
    d = {k: val[k] for k in I.INPUTS}
    rows = torch.arange(len(q))
    ctx = A.context(d, rows, q)
    recent = base(ctx)
    dense = I.reference(d, base, adapter)
    values, audit["starts"] = {}, {}
    for start in STARTS:
        pair = [scores[start+"_mixed_"+k] for k in ("DP", "imitate")]
        kept = [torch.as_tensor(item["kept"], dtype=torch.long) for item in pair]

        def predict(idx):
            mask = torch.ones_like(idx, dtype=torch.bool)
            return recent + adapter(ctx, A.slots(d, rows, q, idx, mask), mask)

        result, residual, error = decompose(*map(predict, kept), dense, val, b)
        change = (kept[0] != kept[1]).any(1).numpy()
        result["disagreement"] = np.repeat(change[:, None], 2, axis=1)
        H.check((result["forecast_distance"][~change] == 0).all(), "matched memory forecasts")
        audit["starts"][start] = dict(
            identity=residual, gram_discrepancy=error, changed_pairs=int(change.sum()),
            full_error=check_error(result["reference_to_target"], dense_mse, "full history by horizon"),
            observed_error=check_error(result["real_to_target"].mean(1), pair[0]["terminal"], "observed pair"),
            imitation_error=check_error(result["imitation_to_target"].mean(1), pair[1]["terminal"], "imitation pair"))
        values[start] = result
    return values, audit


def estimates(array, weights):
    H.check(array.shape == (3, 96, 2) and np.isfinite(array).all(), "paired terminal forecasts")
    seeds = array.reshape(3, 32, 3, 2).mean((2, 3))
    family = seeds.mean(0)
    lo, hi = np.percentile(np.einsum("ij,j->i", weights, family), [2.5, 97.5])
    return dict(diff=family.mean(), lo=lo, hi=hi, seed_diff=seeds.mean(1).tolist(),
                family=family.tolist(), by_seed_family=seeds.tolist(), by_horizon=array.mean((0, 1)).tolist())


def summarize(packs, weights, prior):
    arrays = {s: {k: np.stack([p[s][k] for p in packs]) for k in D.NAMES} for s in STARTS}
    for s in ("terminal", "mixed"):
        arrays[s+"_minus_cold"] = {k: arrays[s][k]-arrays["cold"][k] for k in TERMS}
    out = {}
    for s, metrics in arrays.items():
        out[s] = {k: estimates(x, weights) for k, x in metrics.items()}
        H.close(metrics["delta_real"], metrics["delta_imitation"]+metrics["cross"], s, 1e-10)
        for k in ("diff", "lo", "hi", "seed_diff", "family"):
            H.close(out[s]["delta_real"][k], prior[s]["terminal"][k], (s, k), TOL if s in STARTS else 2*TOL)
    return out


def analyze():
    start = time.perf_counter()
    main, interaction = H.LEARNED/"summary.json", H.LEARNED/"start_interaction.json"
    panel, previous = H.read(main), H.read(interaction)
    H.check(previous["input_sha256"] == H.digest(main) and previous["groups"] == 32 and panel["scope"] == "all"
            and all(x["seed_pairs"] == H.GRID[:3] and x["bootstrap"] == 65433 and x["draws"] == 20000
                    for x in (panel, previous)), "paired study provenance")
    H.check(A.HORIZONS == (6, 12) and A.R == 4 and I.INPUTS == {"q", "p", "actions"}, "forecast scope")
    weights = H.bootstrap(65433)
    results, checks = {}, {}
    for version in H.VERSIONS:
        root = S.DATA/X.T.SOURCE/version
        dev = H.read(H.BASE/version/"validation_clocks.json")
        H.check(H.read(root/"groups.json") == H.FAMILIES and H.digest(root/"validation.pt") == dev["input_sha256"]
                and H.digest(root/"bases.pt") == dev["basis_sha256"], "staged evaluation assets")
        val, b = (A.load(root/name, "cpu") for name in ("validation.pt", "bases.pt"))
        H.check(val["q"].shape == (96,) and val["target"].shape == (96, 2, 5120), "development targets")
        fits = panel["data"][version]["fits"]
        H.check(len(fits) == 3, "three fitted seed pairs")
        packs, audits = zip(*(replay(version, seed, fit, root, val, b) for seed, fit in zip(H.SEEDS, fits)))
        results[version] = summarize(packs, weights, previous["rows"][version])
        checks[version] = dict(inputs=dev["input_sha256"], basis=dev["basis_sha256"], fits=audits)
    return dict(exploratory=True, training="H200", training_schedule="mixed", score="greedy terminal",
                seed_pairs=H.GRID[:3], families=H.FAMILIES[::3], horizons=A.HORIZONS, bootstrap=65433, draws=20000,
                summary_sha256=H.digest(main), start_sha256=H.digest(interaction), code_sha256=H.digest(Path(__file__)),
                replay="cpu", torch=str(torch.__version__), threads=torch.get_num_threads(), seconds=time.perf_counter()-start,
                checks=checks, results=results)


def render(report):
    lines = ["# Why does final forecast error change after mixed training?", "",
             "[Target-by-start analysis](start_interaction.md) · [Paired values and checks](terminal_decomposition.json)", "",
             "Only the final query is scored here. Each matched pair of selectors continued with mixed feedback. "
             "R uses observed-future losses, I imitates the full-prefix forecast T, and Y is the observed future. "
             "Each policy chooses two historical frames. Four recent observations, planned actions and the frozen A6 "
             "world model are shared. T can use every eligible historical frame.", "",
             "Δ = MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.", "",
             "A positive Δ favors imitation. A positive distance term means R is farther from T than I is. "
             "A negative alignment term means the change from I to R points toward the correction Y − T on average. "
             "Each term averages over 5,120 standardized features and horizons +6 and +12. The interaction "
             "subtracts the random-start decomposition from each supervised-start decomposition.", ""]
    for v, rows in report["results"].items():
        lines += [f"## {M.NAMES[v]}", "",
                  "| Start | R error | I error | Full-history error [95%] | Pairs differ |",
                  "|---|---:|---:|---:|---:|"]
        for k, label in STARTS.items():
            x = rows[k]
            lines.append(f"| {label} | {x['real_to_target']['diff']:.6f} | {x['imitation_to_target']['diff']:.6f} "
                         f"| {H.interval(x['reference_to_target'])} | {x['disagreement']['diff']:.1%} |")
        lines += ["", "| Start or interaction | Δ [95%] | Distance term [95%] | Alignment term [95%] |",
                  "|---|---:|---:|---:|"]
        for k, label in (*STARTS.items(), ("terminal_minus_cold", "Final-start interaction"),
                         ("mixed_minus_cold", "Mixed-start interaction")):
            lines.append(f"| {label} | " + " | ".join(H.interval(rows[k][term]) for term in TERMS) + " |")
        lines += ["", "| Start | World model / selector | Δ | Distance term | Alignment term | Full-history MSE |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k, label in STARTS.items():
            for j, (a, b) in enumerate(report["seed_pairs"]):
                cells = " | ".join(f"{rows[k][t]['seed_diff'][j]:+.6f}" for t in TERMS)
                lines.append(f"| {label} | {a} / {b} | {cells} | {rows[k]['reference_to_target']['seed_diff'][j]:.6f} |")
        lines.append("")
    audit = [a for c in report["checks"].values() for f in c["fits"] for a in f["starts"].values()]
    peak = max(max(a[k] for k in ("observed_error", "imitation_error", "full_error")) for a in audit)
    lines += ["## Scope and checks", "",
              "This exploratory analysis reuses 32 development families in both renderings. Intervals use the "
              "same 20,000 paired family resamples with seed 65433 after averaging three siblings and three seed "
              "pairs within each family. They condition on these fits and are unadjusted across comparisons. "
              "Supervised starts include extra training with observed-future labels.", "",
              f"CPU replay used {len(audit)*192:,} archived H200 final pair selections. The largest absolute "
              f"error discrepancy against recorded MSE was {peak:.3g}, including the full-history forecasts. "
              f"The maximum decoded identity residual was {max(a['identity'] for a in audit):.3g}. The independent "
              f"projected calculation differed by at most {max(a['gram_discrepancy'] for a in audit):.3g}. "
              "The saved selections were rescored without rerunning the selector trajectories. The decomposition "
              "describes realized forecast errors. It cannot establish why training selected those frames, whether "
              "the full forecast equals the conditional mean, or how the policies perform on physical actions.", ""]
    return "\n".join(lines)


def main():
    sys.addaudithook(M.guard)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output = H.LEARNED/"terminal_decomposition.json"
    md = output.with_suffix(".md")
    if output.exists() or md.exists():
        raise FileExistsError("Preserving earlier decomposition")
    report = analyze()
    markdown = render(report)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with output.open("x") as f:
        f.write(payload+"\n")
    with md.open("x") as f:
        f.write(markdown)
    print(md)


if __name__ == "__main__":
    main()
