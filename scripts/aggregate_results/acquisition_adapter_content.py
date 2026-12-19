"""Format paired developmental content interventions at the two evaluation clocks."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]/"runs/acquisition_adapter_cross_20261213"


def fmt(v):
    return f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"


def main():
    data = json.loads((ROOT/"content.json").read_text())
    rows = ["# Two slots, different evidence", "",
            "For the observed-future adapter on clean PushT, supplying one marked frame and a recent unmarked frame gave lower final error than two marked frames. The ordering reversed with distractors. It also reversed for the imitation-trained selector's adapter. The unadapted world model showed no clear difference with distractors.", "",
            "[Design](content_plan.md) · [Full scores and seed data](content.json) · [Matched training](README.md)", "",
            "This diagnostic uses privileged timing only after fitting. The one-marked pair includes the first marked frame and the most recently expired frame. The two-marked pair includes the first and last marked frames. Changing the second slot changes the age and the visual content together. A sibling swap changes content while keeping the timestamps and recent inputs fixed. These prescribed contexts are feasible, with no guarantee of optimality.", ""]
    for clock, label in (("terminal","Last pre-push query"),("control","Twenty frames earlier")):
        rows.extend(["## "+label, "", "| Variant | Adapter training | Masked | One | Two | One minus two [95%] | One minus swap [95%] | Two minus swap [95%] |",
                    "|---|---|---:|---:|---:|---:|---:|---:|"])
        for v, name in (("v5b","Clean"),("v5c","Distractors")):
            for k, arm in (("orig","Full history"),("fixed","Fixed mixture"),("obs","Observed selector"),("imit","Imitation selector")):
                d = data[v]["estimates"][clock][k]
                cells = [name,arm]+[f"{d[j][0]:.4f}" for j in ("masked","one","two")]
                cells.extend(fmt(d[j]) for j in ("one-two","one-one_swap","two-two_swap"))
                rows.append("| "+" | ".join(cells)+" |")
        rows.append("")
    rows.append(f"Torch {data['job']} scored the original development episodes. The paired 95% intervals resample 32 families, grouping all three siblings and three fitted seeds together. No new fitting, confirmation data or physical control outcomes enter these diagnostic comparisons.")
    (ROOT/"content.md").write_text("\n".join(rows)+"\n")


if __name__ == "__main__":
    main()
