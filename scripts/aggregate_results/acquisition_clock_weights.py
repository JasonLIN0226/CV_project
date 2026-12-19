"""Post hoc query weights for fixed PushT forecasts. No predictor fitting or inference."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np

import check_pusht_panels_20261213 as H

OUT = H.RUNS/"acquisition_clock_controls_20261213"


def resample(scores, draws):
    H.check(scores.shape == (3, 96) and np.isfinite(scores).all(), "matched episodes")
    family = scores.reshape(3, 32, 3).mean((0, 2))
    boot = family[draws].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(diff=family.mean(), lo=lo, hi=hi, seed_diff=scores.mean(1).tolist(), family=family.tolist())


def contrast(version, draws):
    rows = []
    for seed in H.SEEDS:
        ref = H.source(version, seed)
        packet = H.read(OUT/version/f"controls_{seed}.json")
        H.check(packet["families"] == ref["families"] and packet["seed"] == seed
                and packet["version"] == version and packet["development"] == ref["development"],
                "episode identity")
        times = np.array(packet["clocks"])-packet["first"]+1
        H.check((times > 1).all() and times.sum() == 4572, "query weights")
        d = np.array([np.array(ref["scores"][H.FOCUS][k])-packet["scores"]["A0"][k] for k in H.GREEDY])
        H.close(d[:2].mean(0), d[2], "reference mixed", 1e-6)
        rows.append([d[0], d[1], d[2], d[1]+(d[0]-d[1])/times])
    final, earlier, mixed, equal = np.stack(rows, axis=1)
    rows = dict(final=final, earlier=earlier, mixed=mixed, equal_queries=equal)
    results = {k: resample(x, draws) for k, x in rows.items()}
    weights = np.linspace(0, 1, 101)
    delta = earlier.mean()+(final.mean()-earlier.mean())*weights
    samples = np.array([results[k]["family"] for k in ("earlier", "final")])[:, draws].mean(2).T
    lo, hi = np.percentile(samples[:, :1]*(1-weights)+samples[:, 1:]*weights, [2.5, 97.5], axis=0)
    for idx, k in [(0, "earlier"), (50, "mixed"), (100, "final")]:
        H.close([delta[idx], lo[idx], hi[idx]], [results[k][j] for j in ("diff", "lo", "hi")], k, 1e-6)
    return dict(effects=results, crossing=earlier.mean()/(earlier.mean()-final.mean()),
                weights=weights.tolist(), delta=delta.tolist(), lo=lo.tolist(), hi=hi.tolist())


def plot(results, dest):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    fig.subplots_adjust(left=.09, top=.74, bottom=.22, right=.966, wspace=.12)
    ink, muted = "#172f40", "#425d6b"
    fig.text(.042, .921, "When does retaining two frames improve forecasts?", fontsize=19,
             weight="bold", color=ink)
    fig.text(.042, .857, "PushT   /   Fixed selector after final supervision and mixed DP   /   Compared with four recent frames alone",
             fontsize=11, color=muted)
    for ax, (version, data), name, color in zip(axs, results.items(), ("Clean", "With distractors"),
                                                  ("#146c87", "#ab4c22")):
        ax.set_title(name, loc="left", color=color, fontweight="bold", fontsize=13, pad=8)
        ax.grid(axis="y", color="#d6e0e4", linewidth=.7)
        ax.set_axisbelow(True)
        ax.axhline(0, linewidth=1.2, color=ink)
        ax.axvline(.5, linewidth=1, color="#687d85", linestyle=(0,(3,3)))
        ax.fill_between(data["weights"], data["lo"], data["hi"], color=color, alpha=.14, lw=0)
        ax.plot(data["weights"], data["delta"], color=color, lw=2.4)
        cross = data["crossing"]
        ax.scatter([cross], [0], s=38, zorder=3, color="white", edgecolor=color, lw=1.75)
        ax.annotate(f"{cross:.0%}", xy=(cross, 0), xytext=(15 if cross > .4 else 7, 10), textcoords="offset points",
                    color=color, fontsize=11, weight="bold")
        ax.scatter([.5], [data["delta"][50]], s=40, zorder=4, color=color)
        ax.text(.52, -.154, "50% mixed score", color=muted, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(-.18, .1)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:+.2f}" if abs(y)>1e-8 else "0"))
        ax.tick_params(axis="both", length=0, colors=muted, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Weight on final query", color=ink, labelpad=7)
    axs[0].set_ylabel("MSE difference", color=ink)
    fig.text(.042, .032, "Below zero favors memory. Open circles mark mean crossovers. Shading shows pointwise 95% intervals over 32 development families.",
             fontsize=9.65, color=muted)
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    draws = np.random.default_rng(65433).integers(0, 32, (20_000, 32))
    results = {v: contrast(v, draws) for v in H.VERSIONS}
    data = dict(policy=H.FOCUS, control="A0", post_hoc=True, seed_pairs=H.GRID[:3],
                bootstrap=65433, draws=len(draws), script=H.digest(Path(__file__)), by_rendering=results)
    for k, item in results.items():
        print(k, item["crossing"], H.interval(item["effects"]["equal_queries"]))
    dest = OUT/"weights.json"
    contents = json.dumps(data, allow_nan=False, indent=2)+"\n"
    if dest.exists():
        H.check(dest.read_text() == contents, "changed results")
    else:
        with dest.open("x") as handle:
            handle.write(contents)
    plot(results, OUT/"weights.png")


if __name__ == "__main__":
    main()
