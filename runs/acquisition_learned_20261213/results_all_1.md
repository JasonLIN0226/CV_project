# Interim learned-policy comparison on frozen PushT A6

[Protocol](protocol.md) · [Per-seed scores and paired contrasts](summary_all_1.json)

Scope `all` includes 1 seed pair(s), with world-model seeds [17]. Each estimate averages three siblings and the fitted seeds within each of 32 reused development families. The paired 95% intervals use 20,000 family bootstrap draws and condition on these fits. They are unadjusted across explorations.

MSE averages +6 and +12 standardized feature forecasts. Mixed weights the final query and the mean earlier query equally. All methods have four recent frames and two historical slots. B0 is the unchanged supervised start. CE and DP continue it with fixed-survivor labels and exact policy optimization respectively. The first component of a row name identifies the start and the second gives training feedback. Cold means random initialization.

The imitation target uses the L2M idea of matching the dense forecast. Both PaFu-KV variants use a separate training-only attention model because A6 pools by mean and maximum. These are project adaptations. The panel concerns forecasting on existing logs. Physical success and generalization require separate evaluation.

## Distractors

### Same-start target swaps

Both methods optimize the selector’s exact expected cost. Each row uses the same initial tensors. Positive differences favor full-prefix forecast imitation.

| Start | Training | Observed | Imitation | Observed − imitation [95%] |
|---|---|---:|---:|---:|
| cold | terminal | 0.51328 | 0.50781 | +0.00547 [-0.02187, +0.03425] |
| cold | mixed | 0.67605 | 0.66795 | +0.00810 [-0.00294, +0.02000] |
| terminal | terminal | 0.47854 | 0.46107 | +0.01747 [-0.00413, +0.04176] |
| terminal | mixed | 0.65324 | 0.65398 | -0.00074 [-0.01420, +0.01124] |
| mixed | terminal | 0.45170 | 0.46857 | -0.01687 [-0.04295, +0.00553] |
| mixed | mixed | 0.65028 | 0.65328 | -0.00300 [-0.01650, +0.00966] |

### Mixed error versus every trained control

The reference is the terminal-supervised start followed by mixed observed-future DP. Negative differences favor that policy. The comparison spans different training budgets.

| Control | Mixed MSE | Reference − control [95%] |
|---|---:|---:|
| Reference | 0.65324 | — |
| terminal_terminal_imitate | 0.64921 | +0.00403 [-0.00913, +0.01770] |
| mixed_mixed_imitate | 0.65328 | -0.00004 [-0.01756, +0.01747] |
| terminal_mixed_imitate | 0.65398 | -0.00074 [-0.01420, +0.01124] |
| mixed_terminal_imitate | 0.65423 | -0.00099 [-0.01975, +0.01653] |
| mixed_mixed_CE | 0.65486 | -0.00161 [-0.01618, +0.01290] |
| mixed_terminal_CE | 0.65603 | -0.00279 [-0.02065, +0.01422] |
| mixed_B0 | 0.65747 | -0.00422 [-0.01861, +0.01015] |
| terminal_mixed_CE | 0.66004 | -0.00680 [-0.02178, +0.00858] |
| terminal_B0 | 0.66157 | -0.00833 [-0.02083, +0.00312] |
| terminal_terminal_CE | 0.66370 | -0.01046 [-0.02455, +0.00364] |
| cold_terminal_imitate | 0.66745 | -0.01420 [-0.03180, +0.00258] |
| cold_mixed_imitate | 0.66795 | -0.01470 [-0.03049, +0.00118] |
| pafu_write | 0.67426 | -0.02101 [-0.03652, -0.00532] |
| pafu_rescore | 0.67482 | -0.02157 [-0.03841, -0.00395] |

### Last-checkpoint scores and fitting cost

Updates and mean seconds cover the indicated phase. Add B0 where applicable. Stochastic scores use temperature one. PaFu-KV deploys deterministically.

| Arm | Greedy final | Earlier | Mixed | Stochastic final | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| cold_mixed_DP | 0.52105 | 0.83105 | 0.67605 | 0.52094 | 1350 | 79.9 |
| cold_mixed_imitate | 0.50160 | 0.83429 | 0.66795 | 0.50101 | 1350 | 79.9 |
| cold_terminal_DP | 0.51328 | 0.82816 | 0.67072 | 0.51237 | 1350 | 79.2 |
| cold_terminal_imitate | 0.50781 | 0.82708 | 0.66745 | 0.50876 | 1350 | 86.4 |
| mixed_B0 | 0.48634 | 0.82859 | 0.65747 | 0.64826 | 19410 | 31.4 |
| mixed_mixed_CE | 0.48242 | 0.82730 | 0.65486 | 0.65033 | 41906 | 51.7 |
| mixed_mixed_DP | 0.46994 | 0.83061 | 0.65028 | 0.47163 | 1350 | 80.0 |
| mixed_mixed_imitate | 0.46806 | 0.83850 | 0.65328 | 0.46579 | 1350 | 79.9 |
| mixed_terminal_CE | 0.48126 | 0.83080 | 0.65603 | 0.65073 | 41906 | 51.3 |
| mixed_terminal_DP | 0.45170 | 0.84068 | 0.64619 | 0.45377 | 1350 | 79.3 |
| mixed_terminal_imitate | 0.46857 | 0.83989 | 0.65423 | 0.46806 | 1350 | 79.3 |
| pafu_rescore | 0.51783 | 0.83180 | 0.67482 | — | 100 | 129.9 |
| pafu_write | 0.51764 | 0.83088 | 0.67426 | — | 1000 | 7.5 |
| terminal_B0 | 0.49058 | 0.83256 | 0.66157 | 0.64539 | 19410 | 38.7 |
| terminal_mixed_CE | 0.49459 | 0.82550 | 0.66004 | 0.64640 | 41906 | 51.6 |
| terminal_mixed_DP | 0.47524 | 0.83125 | 0.65324 | 0.47621 | 1350 | 80.1 |
| terminal_mixed_imitate | 0.47058 | 0.83738 | 0.65398 | 0.47083 | 1350 | 79.9 |
| terminal_terminal_CE | 0.49778 | 0.82962 | 0.66370 | 0.64616 | 41906 | 50.8 |
| terminal_terminal_DP | 0.47854 | 0.84002 | 0.65928 | 0.47983 | 1350 | 79.4 |
| terminal_terminal_imitate | 0.46107 | 0.83735 | 0.64921 | 0.46398 | 1350 | 79.2 |

Each auxiliary attention model added 5,400 CPU updates (36.6 seconds on average), shared by both students. The write-once student kept two extra float32 scores. The other student rescored the three items at overflow.

The common all-clock forecast table contains 60,455,316 pairs. Full-prefix imitation additionally uses 138,393 dense forecasts. Table and verification costs are recorded separately in the fit receipts.

## Clean

### Same-start target swaps

Both methods optimize the selector’s exact expected cost. Each row uses the same initial tensors. Positive differences favor full-prefix forecast imitation.

| Start | Training | Observed | Imitation | Observed − imitation [95%] |
|---|---|---:|---:|---:|
| cold | terminal | 0.52885 | 0.56131 | -0.03246 [-0.06420, -0.00436] |
| cold | mixed | 0.69045 | 0.64972 | +0.04072 [+0.02249, +0.05916] |
| terminal | terminal | 0.45575 | 0.45597 | -0.00022 [-0.00717, +0.00618] |
| terminal | mixed | 0.64353 | 0.64762 | -0.00409 [-0.01491, +0.00757] |
| mixed | terminal | 0.45330 | 0.44275 | +0.01055 [+0.00246, +0.02009] |
| mixed | mixed | 0.63225 | 0.64675 | -0.01449 [-0.02517, -0.00278] |

### Mixed error versus every trained control

The reference is the terminal-supervised start followed by mixed observed-future DP. Negative differences favor that policy. The comparison spans different training budgets.

| Control | Mixed MSE | Reference − control [95%] |
|---|---:|---:|
| Reference | 0.64353 | — |
| mixed_terminal_imitate | 0.64641 | -0.00288 [-0.01576, +0.01320] |
| mixed_mixed_imitate | 0.64675 | -0.00322 [-0.01508, +0.01048] |
| terminal_mixed_imitate | 0.64762 | -0.00409 [-0.01491, +0.00757] |
| cold_mixed_imitate | 0.64972 | -0.00619 [-0.01925, +0.00945] |
| terminal_terminal_imitate | 0.65051 | -0.00698 [-0.01798, +0.00477] |
| mixed_B0 | 0.66184 | -0.01830 [-0.03025, -0.00681] |
| mixed_mixed_CE | 0.66372 | -0.02018 [-0.03745, -0.00429] |
| terminal_terminal_CE | 0.66381 | -0.02028 [-0.03489, -0.00414] |
| terminal_B0 | 0.66424 | -0.02071 [-0.03624, -0.00373] |
| mixed_terminal_CE | 0.66425 | -0.02072 [-0.03163, -0.01039] |
| terminal_mixed_CE | 0.66688 | -0.02335 [-0.03922, -0.00527] |
| pafu_rescore | 0.69828 | -0.05475 [-0.07686, -0.03569] |
| pafu_write | 0.70194 | -0.05841 [-0.07972, -0.03932] |
| cold_terminal_imitate | 0.70227 | -0.05874 [-0.07994, -0.03898] |

### Last-checkpoint scores and fitting cost

Updates and mean seconds cover the indicated phase. Add B0 where applicable. Stochastic scores use temperature one. PaFu-KV deploys deterministically.

| Arm | Greedy final | Earlier | Mixed | Stochastic final | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| cold_mixed_DP | 0.55108 | 0.82981 | 0.69045 | 0.55109 | 1350 | 80.0 |
| cold_mixed_imitate | 0.44508 | 0.85436 | 0.64972 | 0.44645 | 1350 | 79.9 |
| cold_terminal_DP | 0.52885 | 0.84075 | 0.68480 | 0.52979 | 1350 | 79.2 |
| cold_terminal_imitate | 0.56131 | 0.84323 | 0.70227 | 0.56164 | 1350 | 88.2 |
| mixed_B0 | 0.47869 | 0.84498 | 0.66184 | 0.66833 | 19410 | 31.4 |
| mixed_mixed_CE | 0.47714 | 0.85029 | 0.66372 | 0.66743 | 41906 | 50.9 |
| mixed_mixed_DP | 0.45885 | 0.80566 | 0.63225 | 0.46442 | 1350 | 79.9 |
| mixed_mixed_imitate | 0.44505 | 0.84845 | 0.64675 | 0.44719 | 1350 | 80.1 |
| mixed_terminal_CE | 0.46334 | 0.86516 | 0.66425 | 0.66531 | 41906 | 51.0 |
| mixed_terminal_DP | 0.45330 | 0.84962 | 0.65146 | 0.45318 | 1350 | 79.2 |
| mixed_terminal_imitate | 0.44275 | 0.85007 | 0.64641 | 0.44460 | 1350 | 79.2 |
| pafu_rescore | 0.56295 | 0.83361 | 0.69828 | — | 100 | 160.3 |
| pafu_write | 0.56703 | 0.83685 | 0.70194 | — | 1000 | 8.2 |
| terminal_B0 | 0.46636 | 0.86213 | 0.66424 | 0.66910 | 19410 | 39.5 |
| terminal_mixed_CE | 0.47625 | 0.85751 | 0.66688 | 0.67701 | 41906 | 50.7 |
| terminal_mixed_DP | 0.48157 | 0.80550 | 0.64353 | 0.47535 | 1350 | 79.9 |
| terminal_mixed_imitate | 0.45128 | 0.84396 | 0.64762 | 0.45390 | 1350 | 79.9 |
| terminal_terminal_CE | 0.46011 | 0.86750 | 0.66381 | 0.67212 | 41906 | 50.5 |
| terminal_terminal_DP | 0.45575 | 0.84915 | 0.65245 | 0.45423 | 1350 | 79.5 |
| terminal_terminal_imitate | 0.45597 | 0.84505 | 0.65051 | 0.45508 | 1350 | 79.3 |

Each auxiliary attention model added 5,400 CPU updates (942.8 seconds on average), shared by both students. The write-once student kept two extra float32 scores. The other student rescored the three items at overflow.

The common all-clock forecast table contains 60,455,316 pairs. Full-prefix imitation additionally uses 138,393 dense forecasts. Table and verification costs are recorded separately in the fit receipts.
