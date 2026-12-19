# Interim learned-policy comparison on frozen PushT A6

[Protocol](protocol.md) · [Per-seed scores and paired contrasts](summary_pafu_3.json)

Scope `pafu` includes 3 seed pair(s), with world-model seeds [17, 29, 43]. Each estimate averages three siblings and the fitted seeds within each of 32 reused development families. The paired 95% intervals use 20,000 family bootstrap draws and condition on these fits. They are unadjusted across explorations.

MSE averages +6 and +12 standardized feature forecasts. Mixed weights the final query and the mean earlier query equally. All methods have four recent frames and two historical slots. B0 is the unchanged supervised start. CE and DP continue it with fixed-survivor labels and exact policy optimization respectively. The first component of a row name identifies the start and the second gives training feedback. Cold means random initialization.

The imitation target uses the L2M idea of matching the dense forecast. Both PaFu-KV variants use a separate training-only attention model because A6 pools by mean and maximum. These are project adaptations. The panel concerns forecasting on existing logs. Physical success and generalization require separate evaluation.

## Distractors

### Mixed error versus every trained control

The reference is the terminal-supervised start followed by mixed observed-future DP. Negative differences favor that policy. The comparison spans different training budgets.

| Control | Mixed MSE | Reference − control [95%] |
|---|---:|---:|
| Reference | 0.65623 | — |
| mixed_terminal_CE | 0.65285 | +0.00338 [-0.00357, +0.01057] |
| mixed_B0 | 0.65676 | -0.00053 [-0.00861, +0.00750] |
| mixed_mixed_CE | 0.65733 | -0.00110 [-0.00784, +0.00519] |
| terminal_terminal_CE | 0.65964 | -0.00341 [-0.01164, +0.00412] |
| terminal_mixed_CE | 0.66302 | -0.00679 [-0.01440, +0.00099] |
| terminal_B0 | 0.66512 | -0.00889 [-0.01739, -0.00075] |
| pafu_write | 0.66527 | -0.00904 [-0.01773, -0.00008] |
| pafu_rescore | 0.66705 | -0.01083 [-0.01944, -0.00201] |

### Last-checkpoint scores and fitting cost

Updates and mean seconds cover the indicated phase. Add B0 where applicable. Stochastic scores use temperature one. PaFu-KV deploys deterministically.

| Arm | Greedy final | Earlier | Mixed | Stochastic final | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| cold_terminal_DP | 0.50519 | 0.82681 | 0.66600 | 0.50497 | 1350 | 79.2 |
| mixed_B0 | 0.48619 | 0.82733 | 0.65676 | 0.62944 | 19410, 19440 | 30.9 |
| mixed_mixed_CE | 0.48889 | 0.82576 | 0.65733 | 0.62846 | 41906, 42059 | 50.7 |
| mixed_mixed_DP | 0.47724 | 0.83054 | 0.65389 | 0.47523 | 1350 | 80.0 |
| mixed_terminal_CE | 0.47574 | 0.82996 | 0.65285 | 0.62936 | 41906, 42059 | 50.4 |
| mixed_terminal_DP | 0.46689 | 0.83893 | 0.65291 | 0.46671 | 1350 | 79.2 |
| pafu_rescore | 0.50436 | 0.82975 | 0.66705 | — | 100 | 129.7 |
| pafu_write | 0.50258 | 0.82795 | 0.66527 | — | 1000 | 7.0 |
| terminal_B0 | 0.49488 | 0.83535 | 0.66512 | 0.62823 | 19410, 19440 | 39.2 |
| terminal_mixed_CE | 0.49700 | 0.82903 | 0.66302 | 0.62865 | 41906, 42059 | 50.4 |
| terminal_mixed_DP | 0.47972 | 0.83274 | 0.65623 | 0.47815 | 1350 | 80.0 |
| terminal_terminal_CE | 0.48492 | 0.83435 | 0.65964 | 0.62722 | 41906, 42059 | 49.8 |
| terminal_terminal_DP | 0.47170 | 0.83584 | 0.65377 | 0.47278 | 1350 | 79.3 |

Each auxiliary attention model added 5,400 CPU updates (36.5 seconds on average), shared by both students. The write-once student kept two extra float32 scores. The other student rescored the three items at overflow.

The common all-clock forecast table contains 60,455,316 pairs. Full-prefix imitation additionally uses 138,393 dense forecasts. Table and verification costs are recorded separately in the fit receipts.

## Clean

### Mixed error versus every trained control

The reference is the terminal-supervised start followed by mixed observed-future DP. Negative differences favor that policy. The comparison spans different training budgets.

| Control | Mixed MSE | Reference − control [95%] |
|---|---:|---:|
| Reference | 0.64283 | — |
| mixed_B0 | 0.65445 | -0.01162 [-0.02114, -0.00164] |
| terminal_mixed_CE | 0.65743 | -0.01460 [-0.02294, -0.00643] |
| mixed_mixed_CE | 0.66007 | -0.01724 [-0.02865, -0.00605] |
| mixed_terminal_CE | 0.66230 | -0.01947 [-0.03114, -0.00739] |
| terminal_terminal_CE | 0.66383 | -0.02100 [-0.03029, -0.01181] |
| terminal_B0 | 0.66407 | -0.02124 [-0.03293, -0.01012] |
| pafu_rescore | 0.69034 | -0.04751 [-0.06246, -0.03260] |
| pafu_write | 0.69552 | -0.05269 [-0.06751, -0.03759] |

### Last-checkpoint scores and fitting cost

Updates and mean seconds cover the indicated phase. Add B0 where applicable. Stochastic scores use temperature one. PaFu-KV deploys deterministically.

| Arm | Greedy final | Earlier | Mixed | Stochastic final | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| cold_terminal_DP | 0.53567 | 0.83604 | 0.68585 | 0.53669 | 1350 | 79.2 |
| mixed_B0 | 0.47297 | 0.83594 | 0.65445 | 0.65930 | 19410, 19440 | 31.5 |
| mixed_mixed_CE | 0.47742 | 0.84271 | 0.66007 | 0.65579 | 41906, 42059 | 51.1 |
| mixed_mixed_DP | 0.47297 | 0.80089 | 0.63693 | 0.47302 | 1350 | 79.9 |
| mixed_terminal_CE | 0.45377 | 0.87084 | 0.66230 | 0.65312 | 41906, 42059 | 51.3 |
| mixed_terminal_DP | 0.44814 | 0.86336 | 0.65575 | 0.44915 | 1350 | 79.2 |
| pafu_rescore | 0.55828 | 0.82240 | 0.69034 | — | 100 | 134.2 |
| pafu_write | 0.56137 | 0.82966 | 0.69552 | — | 1000 | 7.2 |
| terminal_B0 | 0.45816 | 0.86999 | 0.66407 | 0.65218 | 19410, 19440 | 38.9 |
| terminal_mixed_CE | 0.46996 | 0.84489 | 0.65743 | 0.65949 | 41906, 42059 | 51.2 |
| terminal_mixed_DP | 0.48308 | 0.80258 | 0.64283 | 0.48022 | 1350 | 80.0 |
| terminal_terminal_CE | 0.45455 | 0.87311 | 0.66383 | 0.65413 | 41906, 42059 | 50.4 |
| terminal_terminal_DP | 0.45109 | 0.86277 | 0.65693 | 0.44851 | 1350 | 79.4 |

Each auxiliary attention model added 5,400 CPU updates (340.3 seconds on average), shared by both students. The write-once student kept two extra float32 scores. The other student rescored the three items at overflow.

The common all-clock forecast table contains 60,455,316 pairs. Full-prefix imitation additionally uses 138,393 dense forecasts. Table and verification costs are recorded separately in the fit receipts.
