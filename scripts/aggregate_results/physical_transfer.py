"""Format the fixed E4 transfer measurements from the verified paired receipt."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "runs/physical_transfer_20261213"


def main():
    d = json.loads((ROOT/"transfer.json").read_text())
    assert d["models_reproduced"] == 12 and d["decisions_checked"] == 11520
    assert d["intervention_cases"] == 1664 and len(d["seeds"]) == 32
    s = d["scores"]
    def fmt(v):
        return f"{100*v[0]:.2f} [{100*v[1]:.2f}, {100*v[2]:.2f}]"
    lines = ["# Shift in hidden center of gravity", "",
             "[Protocol](protocol.md) · [Paired scores](transfer.json) · [Accepted and rejected seeds](families.json)", "",
             "The same 12 physical prediction models reproduced every one of 11,520 original action choices before transfer. We froze those models and changed only the unobserved mass distribution on 32 new development families. Both friction values, relative action IDs and goals remained fixed. The same scene seeds were paired across mass settings. Exploration can lead to different query poses, so comparisons across scales measure end-to-end transfer. The table shows percent success and percentage-point gains with paired 95% family intervals. Each point averages three training seeds.", "",
             "| Quantity | Nominal | Interpolation | Extrapolation |",
             "|---|---:|---:|---:|"]
    for key, label in (("ceiling","Factual best push"),("state_gain","Matched hidden-state value"),("recent","Recent"),
                       ("coverage","Temporal coverage"), ("streaming","64-byte response summary"), ("full","Full history"),
                       ("full-recent","Full minus recent"), ("full-streaming","Full minus summary"),
                       ("full_regret","Full regret"), ("streaming_regret","Summary regret")):
        lines.append("| " + label + " | " + " | ".join(fmt(s[g][key]) for g in ("nominal","interpolation","extrapolation"))+" |")
    lines.extend(["", "### Change against the same scenes with nominal mass", "",
                  "| Quantity | Interpolation minus nominal | Extrapolation minus nominal |", "|---|---:|---:|"])
    for key in ("ceiling","state_gain","recent","coverage","streaming","full","full-recent","full-streaming","full_regret","streaming_regret"):
        lines.append("| " + key.replace("_"," ") + " | " + " | ".join(fmt(s[g+"-nominal"][key]) for g in ("interpolation","extrapolation"))+" |")
    lines.extend(["", "The primary comparisons use only the four side configurations per scale. The unchanged center case is reported separately in the linked scores. State advantage uses the best common action over four equiprobable alternatives at a matched recent input. Factual success and regret use the actual exploration outcome. A gap between the two measures can reflect a change in achievable success or a change in how well the fitted model chooses a push.", "",
                  f"Torch {d['job']} completed {len(d['seeds'])*14} histories and {d['intervention_cases']*16:,} simulated candidate executions besides checks. "
                  f"The generator rejected {len(d['rejected'])} scene(s) before branching. No fitting used the shifted episodes. These are RGB-derived geometry and action controls. They do not measure transfer by a pretrained visual model.", "",
                  "[Implementation](../../scripts/evaluate/physical_transfer.py) · [Launcher](../../torch/physical_transfer.sbatch)"])
    (ROOT/"results.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
