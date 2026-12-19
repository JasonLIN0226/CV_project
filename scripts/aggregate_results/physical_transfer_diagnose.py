"""Document matched physical response diagnostics and deterministic tie sensitivity."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]/"runs/physical_transfer_20261213"


def percent(x):
    return f"{100*x[0]:.2f} [{100*x[1]:.2f}, {100*x[2]:.2f}]"


def main():
    d = json.loads((ROOT/"diagnosis.json").read_text())
    ties = json.loads((ROOT/"ties.json").read_text())
    lines = ["# Which part of the physical model failed under mass shift?", "",
             "The original full-history model rarely chose a successful push at intermediate masses despite almost every case having a successful option. To investigate, we separated inferring the side of the mass from choosing a push given that estimate.",
             "", "[Original transfer study](results.md) · [Diagnostic design](diagnosis_plan.md) · [All metrics](diagnosis.json) · [Tie sensitivity](ties.json)", "",
             "Each training condition uses 64 additional training scenes with four configurations per scene, restricting the diagnostic to side masses. Nominal fits use the original two side locations. Matched fits receive labels from the shifted mass locations. These are 256-history models, separate from the original 768-history models. The evaluation scenes are identical to the transfer screen. The classifier uses labels for side during fitting. A matched table additionally assumes that the test regime is known. These are explanatory controls.", "",
             "| Accuracy or success (%) and paired changes (pp) | Intermediate mass | More extreme mass |", "|---|---:|---:|"]
    for label,k in (("Side classification, original physics","old_classification_full"),
                    ("Side classification, matched physics","new_classification_full"),
                    ("Original classifier and original push table","old_classification_old_lookup_full"),
                    ("Original classifier and matched push table","old_classification_new_lookup_full"),
                    ("Both matched","new_classification_new_lookup_full"),
                    ("Change table with original classifier","mapping_only_full"),
                    ("Then change classifier","classifier_only_full"),
                    ("Change table given true side","lookup_given_true_side"),
                    ("Direct action model, original physics","old_direct_full"),
                    ("Direct action model, matched physics","new_direct_full"),
                    ("Recent only, matched physics","new_direct_recent"),
                    ("64-byte summary, matched physics","new_direct_streaming"),
                    ("Matched full minus recent","matched_full_recent"),
                    ("Matched full minus streaming","matched_full_streaming")):
        lines.append("| "+label+" | "+" | ".join(percent(d[g][k]) for g in ("interpolation","extrapolation"))+" |")
    lines.extend(["", "The original full-history classifier still often recovered the correct side. Holding its estimates fixed, replacing only the predicted success of the candidate pushes recovered most of the gain in this diagnostic. This substitution order matters. It does not identify a unique decomposition of the original model's error.", "",
                  "## Does the choice among ties explain this gain?", "",
                  "The initial analysis preferred the first action with maximum predicted success. This exploratory audit averages exactly over tied choices and also restricts to goals where some training push succeeded on each side in both regimes. It reproduces the initial first-ID results before changing the tie rule.", "",
                  "| Change in success after replacing the table (pp) | Intermediate | More extreme |", "|---|---:|---:|"])
    for label,a,k in (("Original predicted side, uniform ties","predicted_uniform","gain"),
                      ("Original predicted side, uniform ties, supported goals only","predicted_uniform","common_support_gain"),
                      ("True side, uniform ties","true_uniform","gain"),
                      ("True side, uniform ties, supported goals only","true_uniform","common_support_gain")):
        lines.append("| "+label+" | "+" | ".join(percent(ties[g][a][k]) for g in ("interpolation","extrapolation"))+" |")
    goals = [-30,-15,0,15,30]
    for g in ("interpolation","extrapolation"):
        lines.append("\nSupported goals for "+g+" were "+", ".join(str(goals[j])+"°" for j in ties[g]["shared_supported_goal_ids"])+".")
    lines.extend(["", f"Torch {d['job']} generated matched training outcomes. Torch {ties['job']} checked tied actions without further simulator interactions. The intervals use 20,000 paired resamples of 32 development families conditional on the fitted models. The simulator uses RGB-derived geometry and observed commands. No selector was trained. This study does not show transfer by a pretrained visual model.", "",
                  "[Diagnostic implementation](../../scripts/evaluate/physical_transfer_diagnose.py) · [Tie analysis](../../scripts/evaluate/physical_transfer_ties.py)"])
    (ROOT/"diagnosis.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
