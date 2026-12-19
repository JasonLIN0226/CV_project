"""Post hoc paired target by initialization analysis using verified A6 forecasts."""
import json

import numpy as np

import check_pusht_panels_20261213 as audit


def summarize(x, weights):
    if x.shape != (3, 96) or not np.isfinite(x).all():
        raise ValueError("Missing paired trajectories")
    family = x.reshape(3, 32, 3).mean((0, 2))
    lo, hi = np.percentile(weights @ family, (2.5, 97.5))
    return dict(diff=family.mean(), lo=lo, hi=hi, seed_diff=x.mean(1).tolist(), family=family.tolist())


def contrasts(version, panel):
    fits = [audit.learned_fit(version, m, "all", meta) for m, meta in zip(audit.SEEDS, panel["fits"])]

    def score(source, method):
        return np.stack([fit[f"{source}_mixed_{method}"][:3] for fit in fits])

    result = {}
    for source in ("cold", "terminal", "mixed"):
        result[source] = score(source, "DP")-score(source, "imitate")
    for source in ("terminal", "mixed"):
        stem = source + "_minus_cold"
        result[stem] = result[source]-result["cold"]
        for method in ("DP", "imitate"):
            result[stem+"_"+method] = score(source, method)-score("cold", method)
        audit.close(result[stem], result[stem+"_DP"]-result[stem+"_imitate"], stem)
    return result


def main():
    audit.learned("all", 3)
    summary = audit.LEARNED/"summary.json"
    panel = audit.read(summary)["data"]
    weights = audit.bootstrap(65433)
    rows = {v: contrasts(v, panel[v]) for v in audit.VERSIONS}
    rows["v5b_minus_v5c"] = {k: x-rows["v5c"][k] for k, x in rows["v5b"].items()}
    output = {}
    lines = ["# How much does the observed-future target depend on the start?", "",
             "Exploratory follow-up to the [matched H200 study](results.md), designed after seeing its results. "
             "All arms use mixed feedback. For each start, Δ is greedy observed-target MSE minus imitation MSE. "
             "Negative Δ favors observed targets. The interaction subtracts the cold Δ from each supervised Δ. "
             "A negative interaction means that the supervised start helped the observed-target fit more.", "",
             "The supervised fits have already seen labels from observed futures. The comparison to cold training "
             "includes that extra training. It cannot identify an effect of initialization alone. "
             "The same 32 development families enter both renderings. Paired 95% intervals condition on three seed "
             "pairs and use 20,000 shared family resamples. They are unadjusted for multiple comparisons. "
             "The [underlying differences](start_interaction.json) include all family and seed estimates.", ""]
    names = ("Clean", "Distractors", "Clean minus distractors")
    tests = ("cold", "terminal", "mixed", "terminal_minus_cold", "mixed_minus_cold",
             "terminal_minus_cold_DP", "terminal_minus_cold_imitate", "mixed_minus_cold_DP", "mixed_minus_cold_imitate")
    labels = ("Δ random start", "Δ final-supervised start", "Δ mixed-supervised start", "Final-start interaction",
              "Mixed-start interaction", "Final start − cold, observed", "Final start − cold, imitation",
              "Mixed start − cold, observed", "Mixed start − cold, imitation")
    for (v, data), name in zip(rows.items(), names):
        lines += ["## "+name, "", "| Difference | Mixed [95%] | Earlier [95%] | Final [95%] | Mixed by seed 17, 29, 43 |",
                  "|---|---:|---:|---:|---:|"]
        output[v] = {}
        for k, label in zip(tests, labels):
            values = data[k]
            audit.close(values[:, 2], values[:, :2].mean(1), k, 3e-7)
            stats = {m: summarize(values[:, i], weights) for i, m in enumerate(audit.GREEDY)}
            if k in ("cold", "terminal", "mixed") and v in panel:
                for m, g in stats.items():
                    ref = panel[v]["contrasts"][m][k+"_mixed_DP"][k+"_mixed_imitate"]
                    for key in ref:
                        audit.close(g[key], ref[key], (k, m, key))
            output[v][k] = stats
            cells = [audit.interval(stats[m]) for m in ("mixed", "early", "terminal")]
            cells.append(", ".join(f"{x:+.5f}" for x in stats["mixed"]["seed_diff"]))
            lines.append("| "+label+" | "+" | ".join(cells)+" |")
        lines.append("")
    result = dict(input_sha256=audit.digest(summary), groups=32, bootstrap=65433, draws=20000,
                  seed_pairs=audit.GRID[:3], rows=output)
    (audit.LEARNED/"start_interaction.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    (audit.LEARNED/"start_interaction.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
