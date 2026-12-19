# Shift in hidden center of gravity

[Protocol](protocol.md) · [Paired scores](transfer.json) · [Accepted and rejected seeds](families.json)

The same 12 physical prediction models reproduced every one of 11,520 original action choices before transfer. We froze those models and changed only the unobserved mass distribution on 32 new development families. Both friction values, relative action IDs and goals remained fixed. The same scene seeds were paired across mass settings. Exploration can lead to different query poses, so comparisons across scales measure end-to-end transfer. The table shows percent success and percentage-point gains with paired 95% family intervals. Each point averages three training seeds.

| Quantity | Nominal | Interpolation | Extrapolation |
|---|---:|---:|---:|
| Factual best push | 80.16 [80.00, 80.47] | 99.84 [99.53, 100.00] | 60.47 [60.00, 61.09] |
| Matched hidden-state value | 20.00 [20.00, 20.00] | 29.69 [29.06, 30.00] | 10.23 [10.04, 10.47] |
| Recent | 50.83 [47.66, 54.06] | 29.84 [29.17, 30.47] | 34.38 [32.81, 35.94] |
| Temporal coverage | 68.75 [64.84, 72.45] | 30.10 [29.48, 30.68] | 31.35 [29.37, 33.33] |
| 64-byte response summary | 74.79 [72.14, 77.19] | 30.21 [29.53, 30.89] | 27.97 [26.72, 29.22] |
| Full history | 75.05 [72.14, 77.60] | 30.26 [29.53, 30.94] | 28.07 [26.77, 29.43] |
| Full minus recent | 24.22 [19.90, 28.33] | 0.42 [-0.16, 1.04] | -6.30 [-8.28, -4.27] |
| Full minus summary | 0.26 [-1.04, 1.61] | 0.05 [-0.68, 0.68] | 0.10 [0.00, 0.31] |
| Full regret | 5.10 [2.45, 8.23] | 69.58 [68.80, 70.36] | 32.40 [31.20, 33.65] |
| Summary regret | 5.36 [2.81, 8.28] | 69.64 [68.65, 70.47] | 32.50 [31.25, 33.75] |

### Change against the same scenes with nominal mass

| Quantity | Interpolation minus nominal | Extrapolation minus nominal |
|---|---:|---:|
| ceiling | 19.69 [19.22, 20.00] | -19.69 [-20.31, -19.06] |
| state gain | 9.69 [9.06, 10.00] | -9.77 [-9.96, -9.53] |
| recent | -20.99 [-24.53, -17.55] | -16.46 [-19.79, -13.07] |
| coverage | -38.65 [-42.40, -34.58] | -37.40 [-42.40, -32.24] |
| streaming | -44.58 [-47.08, -41.82] | -46.82 [-49.64, -43.75] |
| full | -44.79 [-47.66, -41.51] | -46.98 [-50.05, -43.54] |
| full-recent | -23.80 [-28.02, -19.43] | -30.52 [-34.95, -26.14] |
| full-streaming | -0.21 [-1.61, 1.20] | -0.16 [-1.61, 1.30] |
| full regret | 64.48 [60.89, 67.55] | 27.29 [23.75, 30.42] |
| streaming regret | 64.27 [61.15, 66.98] | 27.14 [23.85, 30.05] |

The primary comparisons use only the four side configurations per scale. The unchanged center case is reported separately in the linked scores. State advantage uses the best common action over four equiprobable alternatives at a matched recent input. Factual success and regret use the actual exploration outcome. A gap between the two measures can reflect a change in achievable success or a change in how well the fitted model chooses a push.

Torch 26495295 completed 448 histories and 26,624 simulated candidate executions besides checks. The generator rejected 1 scene(s) before branching. No fitting used the shifted episodes. These are RGB-derived geometry and action controls. They do not measure transfer by a pretrained visual model.

[Implementation](../../scripts/evaluate/physical_transfer.py) · [Launcher](../../torch/physical_transfer.sbatch)
