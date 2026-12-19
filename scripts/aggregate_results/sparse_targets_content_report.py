"""Render the outcome decomposition on identical recent inputs and actions."""
from pathlib import Path
import sys
from scripts.aggregate_results import sparse_targets_report as R

G,OUT = R.G,R.OUT


def render(arms):
    rows = []
    for arm in arms:
        d = G.read(OUT/f"{arm}_content.json")
        assert d["source"]==G.sha(Path(__file__).with_name("sparse_targets_content.py"))
        assert d["replay"]==G.sha(OUT/f"{arm}_results.json") and d["plan"]==G.sha(OUT/"content_plan.md")
        rows.append((arm,d["scores"]))
    lines = ["# Does the model recover differences between physical outcomes?", "",
             "[Plan](content_plan.md) · [Replay code](../../scripts/aggregate_results/sparse_targets_content.py)", "",
             "Each group has three histories with the same recorded commands and recent images, but different outcomes. A model that ignores the differences in earlier observations must give the same prediction to each sibling. The model can still change the common part of its forecast. All metrics are +6 and +12 feature MSE at the last query on the 192-step extension.", "",
             "For each sibling let e be its predicted minus measured outcome vector. The shared error is the squared norm of the within-family mean of e divided by its dimension. The centered error is MSE after subtracting that mean from each error. These components add exactly to the total within each family. Centered error measures recovery of sibling differences. Neither component measures executed success.", "",
             "| Training condition | Total MSE | Shared | Centered | Correct − swapped MSE [95%] |",
             "|---|---:|---:|---:|---:|"]
    def append(k,label,m):
        scores = " | ".join(f'{m[k][tag]["mean"]:.5f}' for tag in ("loss","shared","centered"))
        swap = "—" if k=="recent" else R.fmt(m[k+"_correct_minus_swap"]["loss"])
        lines.append(f"| {label} | {scores} | {swap} |")
    for name,label in [("recent","Recent only"),("empty","World model with memory masked"),("full","Full archive")]:
        assert all(s[name]==rows[0][1][name] for _,s in rows)
        append(name,label,rows[0][1])
    for arm,s in rows:
        for k in R.NAMES:
            append(k,R.LABELS[arm]+" · "+k,s)
    lines += ["", "The swap substitutes the other two siblings' visual features at exactly the same selected times, averaging their losses. Correct minus swapped below zero indicates a benefit from the correct visual content. The wrong history may actively mislead the model. Keeping the selected indices can preserve information about which history was encountered. The empty control is invariant to replacement.", "",
              "| Observed − imitation | Total [95%] | Shared [95%] | Centered [95%] |",
              "|---|---:|---:|---:|"]
    for arm,s in rows:
        d = s["observed_minus_imitation"]
        lines.append(f"| [{R.LABELS[arm]}]({arm}_content.json) | "+" | ".join(R.fmt(d[k]) for k in ("loss","shared","centered"))+" |")
    lines += ["","| Training condition | Correct minus masked MSE [95%] | Shared [95%] | Centered [95%] |","|---|---:|---:|---:|"]
    for arm,s in rows:
        for name in R.NAMES:
            d = s[name+"_minus_empty"]
            lines.append(f"| {R.LABELS[arm]} · {name} | "+" | ".join(R.fmt(d[k]) for k in ("loss","shared","centered"))+" |")
    lines += ["", "Paired intervals use 20,000 bootstrap draws of 32 physical families, preserving siblings and all three fits together. The comparisons condition on fitted parameters. No confirmation trajectories or policy updates. The full-context and empty comparisons change the amount of information available at execution. They are diagnostic controls.", ""]
    return "\n".join(lines)


if __name__=="__main__":
    arms = sys.argv[1:]
    dest = OUT/("content.md" if set(arms)==set(R.LABELS) else "cpu_content.md")
    with dest.open("x") as f:
        f.write(render(arms))
