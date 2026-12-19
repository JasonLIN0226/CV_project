"""Format the prespecified native-stride contrasts without model or data access."""
import json
import os
from pathlib import Path


def interval(row):
    if row is None:
        return "unavailable"
    return f"{row['mean']:+.6f} [{row['lo']:+.6f}, {row['hi']:+.6f}]"


def value(row):
    return "unavailable" if row is None else f"{row['mean']:.6f}"


def main():
    out = Path(os.environ["BM_REPO"])/"runs/independent_lewm_20261212"
    def read(key):
        return json.loads((out/f"native_{key}.json").read_text())
    train, val, report = read("train"), read("validation"), read("results")
    fits = [read(f"fit_{s}") for s in [17, 29, 43]]
    terminal, ordinary = report["terminal"], report["ordinary"]
    c, early = terminal["contrasts"], ordinary["contrasts"]
    tests = {"Acquisition over A0 and A-empty": [c["A4_minus_A0"], c["A4_minus_empty"]],
             "Selection over all tested bounded rules": [c["A4_minus_"+k] for k in ("random", "FIFO", "coverage", "visual")],
             "Correct content over masking and swapping": [c["A4_minus_mask"], c["A4_minus_swap"]],
             "Ordinary-step preservation within 5%": [early["A4_minus_1.05A0"]]}
    verdict = {k: ("Passed" if all(row is not None and row["hi"] < 0 for row in rows) else
                   "Contradicted" if any(row is not None and row["lo"] > 0 for row in rows) else "Inconclusive")
               for k, rows in tests.items()}
    methods = {"A0": "A0 frozen", "empty": "A-empty", "mask": "Shared adapter masked", "random": "A2 uniform",
               "FIFO": "A3 FIFO", "coverage": "Endpoints", "visual": "Largest visual change", "A4": "A4 greedy",
               "stochastic": "A4 stochastic", "swap": "A4 age-matched swap", "full": "Larger full archive"}
    lines = ["# Native stride acquisition on the frozen LeWM predictor", "",
             "**TL;DR** " + " · ".join(f"{name} ({result.lower()})" for name, result in verdict.items()) + ".", "",
             "[Plan](acquisition_plan.md) · [Configuration](native_config.json) · [Native model check](README.md) · "
             "[Per-seed results](native_results.json) · [Episode outcomes](native_outcomes.npz)", "",
             "The primary comparison includes every v5b development family. Each archive receives only every fifth observation. "
             "All scored errors are MSE in LeWM’s unchanged 192-dimensional projection. "
             "The ordinary block ends at the query and the terminal block ends five controls later. "
             "A0 is the untouched public predictor. A-empty has the same residual capacity and updates as the shared history adapter. "
             "All history rules use that one adapter per reader seed. The two-slot limit also applies to age-matched content swaps.", "",
             "| Arm | Terminal | Ordinary | A4 greedy minus arm, terminal 95% interval |",
             "|---|---:|---:|---:|"]
    for k, label in methods.items():
        diff = interval(c["A4_minus_"+k]) if k != "A4" else "—"
        lines.append(f"| {label} | {value(terminal['scores'][k])} | {value(ordinary['scores'][k])} | {diff} |")
    lines += ["", f"A4 ordinary risk minus 1.05 times A0 is {interval(early['A4_minus_1.05A0'])}. "
              f"Additional training without history gives A-empty minus A0 {interval(c['empty_minus_A0'])} at the terminal clock. "
              f"Uniform minus A-empty is {interval(c['random_minus_empty'])} and FIFO minus A-empty {interval(c['FIFO_minus_empty'])}.", "",
              "All paired 95% percentile intervals use 20,000 resamples of physical families after averaging "
              "their three siblings and nine crossed seed combinations. They condition on these seeds, and on the chosen donors for swaps. "
              f"Unavailable swap episode-seed combinations numbered {terminal['swap_missing_episode_seed_cells']} at the terminal clock "
              f"and {ordinary['swap_missing_episode_seed_cells']} at the ordinary clock. Policy checks compare greedy deployment to hard dynamic programming.", "",
              "## Diagnostic breakdown", "",
              "At the native observation cadence, 18 families have distinguishable sibling histories and 14 do not. "
              "The following strata describe the mechanism and have no effect on the primary analysis.", "",
              "| Earlier native histories | Families | A0 | A4 | A4 − A0 |", "|---|---:|---:|---:|---:|"]
    for k, label in [("visible", "Distinguishable"), ("invisible", "Identical")]:
        d = terminal["diagnostic_only"][k]
        lines.append(f"| {label} | {d['A0']['families']} | {value(d['A0'])} | {value(d['A4'])} | {interval(d['A4_minus_A0'])} |")
    part = terminal["decomposition"]["A0"]
    lines += ["", "An exact decomposition of the three sibling errors assigns the A4 versus A0 difference to "
              f"error in the family mean {interval(part['A4_minus_common'])} and "
              f"error in the centered sibling differences {interval(part['A4_minus_difference'])}. "
              "A gain in the first component alone cannot show recovery of the hidden physical difference.", "",
              "## Costs and limits", "",
              f"Training and development preprocessing used jobs {train['job']} and {val['job']}, "
              f"with {train['reader']['frames_encoded']+train['selector']['frames_encoded']:,} training frame encodings and "
              f"{val['validation']['frames_encoded']:,} validation frame encodings. The frozen base made 5,760 training and 192 validation forecasts. "
              "No teacher calls, simulator interactions, full-rate writes or predictor updates occurred. "
              "The two slots occupy 1,552 bytes beyond the common recent window. The shared command conversion uses 32 bytes of dynamic state.", "",
              f"Each adapter has {fits[0]['adapters']['parameters_each']:,} parameters and took {fits[0]['adapters']['updates_each']:,} updates. "
              f"Each selector has {fits[0]['actors']['17']['parameters']:,} parameters and took {fits[0]['actors']['17']['updates']:,} updates. "
              f"The terminal cost table required {fits[0]['cost_table_calls']:,} pair forecasts per reader, reused by the three selectors. "
              f"Evaluation used {report['adapter_calls_excluding_latency']:,} adapter examples excluding timing calls.", "",
              "| Reader | Both adapters (s) | Table (s) | Three selectors (s) | Adapter (ms) | Selector per episode (ms) |",
              "|---|---:|---:|---:|---:|---:|"]
    for fit in fits:
        s = fit["reader"]
        clock = report["timing"][str(s)]
        actor_s = sum(x["seconds"] for x in fit["actors"].values())
        lines.append(f"| [{s}](native_fit_{s}.json) | {fit['adapters']['seconds']:.2f} | "
                     f"{fit['cost_table_seconds']:.2f} | {actor_s:.2f} | {clock['adapter_ms']:.3f} | {clock['selector_episode_ms']:.3f} |")
    lines += ["", f"Fit job {fits[0]['job']} used {fits[0]['device']}. Scoring job {report['job']} ran on CPU. "
              "Latency excludes native frame encoding and the untouched base predictor. Each measure uses 50 samples after five warmups. "
              "These outcomes address development forecast risk only. There is no test evaluation, physical success estimate, "
              "or claim of transfer to v5c, which failed its ordinary-step preflight.", ""]
    (out/"acquisition.md").write_text("\n".join(lines))
    print(verdict)


if __name__ == "__main__":
    main()
