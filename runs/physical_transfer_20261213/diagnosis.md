# Which part of the physical model failed under mass shift?

The original full-history model rarely chose a successful push at intermediate masses despite almost every case having a successful option. To investigate, we separated inferring the side of the mass from choosing a push given that estimate.

[Original transfer study](results.md) · [Diagnostic design](diagnosis_plan.md) · [All metrics](diagnosis.json) · [Tie sensitivity](ties.json)

Each training condition uses 64 additional training scenes with four configurations per scene, restricting the diagnostic to side masses. Nominal fits use the original two side locations. Matched fits receive labels from the shifted mass locations. These are 256-history models, separate from the original 768-history models. The evaluation scenes are identical to the transfer screen. The classifier uses labels for side during fitting. A matched table additionally assumes that the test regime is known. These are explanatory controls.

| Accuracy or success (%) and paired changes (pp) | Intermediate mass | More extreme mass |
|---|---:|---:|
| Side classification, original physics | 79.95 [72.66, 86.72] | 100.00 [100.00, 100.00] |
| Side classification, matched physics | 80.47 [72.92, 87.76] | 100.00 [100.00, 100.00] |
| Original classifier and original push table | 19.64 [17.66, 21.67] | 27.97 [26.72, 29.22] |
| Original classifier and matched push table | 87.34 [83.12, 91.56] | 60.00 [59.53, 60.47] |
| Both matched | 87.50 [82.81, 91.88] | 60.00 [59.53, 60.47] |
| Change table with original classifier | 67.71 [62.81, 72.19] | 32.03 [30.47, 33.44] |
| Then change classifier | 0.16 [-4.69, 5.00] | 0.00 [0.00, 0.00] |
| Change table given true side | 79.06 [77.50, 80.00] | 32.03 [30.47, 33.44] |
| Direct action model, original physics | 11.72 [10.83, 12.76] | 27.97 [26.72, 29.22] |
| Direct action model, matched physics | 87.81 [83.28, 92.19] | 60.00 [59.53, 60.47] |
| Recent only, matched physics | 74.84 [68.65, 80.94] | 48.85 [47.24, 50.47] |
| 64-byte summary, matched physics | 88.33 [83.80, 92.81] | 60.00 [59.53, 60.47] |
| Matched full minus recent | 12.97 [6.67, 19.64] | 11.15 [9.43, 12.81] |
| Matched full minus streaming | -0.52 [-2.86, 1.35] | 0.00 [0.00, 0.00] |

The original full-history classifier still often recovered the correct side. Holding its estimates fixed, replacing only the predicted success of the candidate pushes recovered most of the gain in this diagnostic. This substitution order matters. It does not identify a unique decomposition of the original model's error.

## Does the choice among ties explain this gain?

The initial analysis preferred the first action with maximum predicted success. This exploratory audit averages exactly over tied choices and also restricts to goals where some training push succeeded on each side in both regimes. It reproduces the initial first-ID results before changing the tie rule.

| Change in success after replacing the table (pp) | Intermediate | More extreme |
|---|---:|---:|
| Original predicted side, uniform ties | 65.69 [60.23, 70.90] | 32.04 [30.48, 33.44] |
| Original predicted side, uniform ties, supported goals only | 71.60 [65.24, 77.81] | 40.05 [38.10, 41.80] |
| True side, uniform ties | 80.10 [78.30, 81.18] | 32.04 [30.48, 33.44] |
| True side, uniform ties, supported goals only | 89.12 [86.86, 90.46] | 40.05 [38.10, 41.80] |

Supported goals for interpolation were -30°, -15°, 0°, 15°.

Supported goals for extrapolation were -30°, -15°, 0°, 15°.

Torch 26495821 generated matched training outcomes. Torch 26496008 checked tied actions without further simulator interactions. The intervals use 20,000 paired resamples of 32 development families conditional on the fitted models. The simulator uses RGB-derived geometry and observed commands. No selector was trained. This study does not show transfer by a pretrained visual model.

[Diagnostic implementation](../../scripts/evaluate/physical_transfer_diagnose.py) · [Tie analysis](../../scripts/evaluate/physical_transfer_ties.py)
