# Longer physical delays on the same PushT pushes

[Plan](hold_plan.md) · [Simulator replay](hold_replay.md) · [New image checks](hold_encode.json)

Frozen policies trained with 45–51 decisions were deployed for 45–51, 109–115 and 237–243 decisions. The extra commands hold the pusher still before its final approach. The distractors pause with the hold. The recent images, planned controls and observed futures at the last query agree exactly. No selector is retrained.

Final MSE averages the +6 and +12 full feature errors, lower is better. A hit means at least one of the three transient marked frames is present. The privileged pair contains both endpoint frames of the display. Resetting their ages in the final forecast changes only two scalar world model inputs.

## Clean

| Policy | Native | +64 | +192 | +192 minus native [95%] | Hit % native / +64 / +192 |
|---|---:|---:|---:|---:|---:|
| Recent only | 0.61547 | 0.61547 | 0.61547 | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.67544 | 0.67544 | 0.67544 | +0.00000 [+0.00000, +0.00000] | 0.0 / 0.0 / 0.0 |
| Visual diversity | 0.46111 | 0.46331 | 0.47035 | +0.00924 [+0.00351, +0.01608] | 95.8 / 95.8 / 95.8 |
| Known marker pair | 0.56138 | 0.56234 | 0.56662 | +0.00523 [+0.00202, +0.00859] | 100.0 / 100.0 / 100.0 |
| Same pair, original age | 0.56138 | 0.56138 | 0.56138 | +0.00000 [+0.00000, +0.00000] | 100.0 / 100.0 / 100.0 |
| Supervised start | 0.47297 | 0.47396 | 0.48073 | +0.00776 [+0.00058, +0.01555] | 84.7 / 85.8 / 85.8 |
| Continued supervision | 0.47742 | 0.47834 | 0.48421 | +0.00679 [+0.00198, +0.01214] | 82.3 / 81.9 / 81.6 |
| Supervised start, exact DP | 0.47297 | 0.47034 | 0.47310 | +0.00013 [-0.00648, +0.00680] | 93.1 / 93.1 / 93.1 |
| Random start, mixed DP | 0.55328 | 0.55417 | 0.55660 | +0.00332 [-0.00185, +0.00807] | 87.5 / 87.5 / 87.8 |
| Random start, terminal DP | 0.53567 | 0.53734 | 0.54290 | +0.00723 [+0.00292, +0.01216] | 85.8 / 85.8 / 85.8 |
| Supervised start, table 16 | 0.46742 | 0.46699 | 0.47214 | +0.00472 [-0.00271, +0.01265] | 94.8 / 95.1 / 95.1 |
| Random start, table 16 | 0.54302 | 0.54390 | 0.54764 | +0.00462 [+0.00148, +0.00797] | 86.8 / 86.8 / 86.8 |
| Supervised start, sparse 16 | 0.46523 | 0.46668 | 0.47130 | +0.00607 [+0.00111, +0.01161] | 96.2 / 96.2 / 96.2 |
| Random start, sparse 16 | 0.53719 | 0.53829 | 0.54210 | +0.00491 [+0.00158, +0.00845] | 88.9 / 88.9 / 88.9 |
| Supervised start, sparse 4 | 0.46901 | 0.47079 | 0.47723 | +0.00823 [+0.00261, +0.01437] | 94.8 / 94.8 / 94.8 |
| Random start, sparse 4 (CPU) | 0.50595 | 0.50695 | 0.51122 | +0.00527 [+0.00157, +0.00928] | 92.0 / 92.0 / 92.0 |

| Paired forecast contrast | Native [95%] | +64 [95%] | +192 [95%] |
|---|---:|---:|---:|
| Known marker pair − Recent only | -0.05408 [-0.07346, -0.03439] | -0.05313 [-0.07225, -0.03369] | -0.04885 [-0.06735, -0.02975] |
| Supervised start, sparse 16 − Supervised start, exact DP | -0.00773 [-0.01898, +0.00348] | -0.00367 [-0.01489, +0.00734] | -0.00180 [-0.01123, +0.00803] |
| Supervised start, sparse 16 − Continued supervision | -0.01219 [-0.02791, +0.00340] | -0.01166 [-0.02759, +0.00396] | -0.01290 [-0.02816, +0.00223] |
| Supervised start, sparse 16 − Supervised start, table 16 | -0.00219 [-0.01055, +0.00633] | -0.00032 [-0.00894, +0.00823] | -0.00083 [-0.00840, +0.00681] |
| Random start, sparse 16 − Random start, mixed DP | -0.01609 [-0.03902, +0.00489] | -0.01588 [-0.03889, +0.00509] | -0.01450 [-0.03739, +0.00568] |
| Random start, sparse 4 (CPU) − Random start, mixed DP | -0.04733 [-0.06747, -0.02681] | -0.04721 [-0.06758, -0.02654] | -0.04538 [-0.06622, -0.02466] |

CPU inference disagreed with the original final subset on 0 of 3168 policy-episode replays at native length. All delay contrasts use the same CPU inference implementation. The original training hardware is listed in the fit report.

## Distractors

| Policy | Native | +64 | +192 | +192 minus native [95%] | Hit % native / +64 / +192 |
|---|---:|---:|---:|---:|---:|
| Recent only | 0.56149 | 0.56149 | 0.56149 | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.64390 | 0.64390 | 0.64390 | +0.00000 [+0.00000, +0.00000] | 0.0 / 0.0 / 0.0 |
| Visual diversity | 0.56035 | 0.56051 | 0.56155 | +0.00119 [-0.00294, +0.00554] | 55.2 / 55.2 / 55.2 |
| Known marker pair | 0.50912 | 0.50863 | 0.50935 | +0.00024 [-0.00580, +0.00656] | 100.0 / 100.0 / 100.0 |
| Same pair, original age | 0.50912 | 0.50912 | 0.50912 | +0.00000 [+0.00000, +0.00000] | 100.0 / 100.0 / 100.0 |
| Supervised start | 0.48619 | 0.48582 | 0.48555 | -0.00064 [-0.00754, +0.00632] | 78.1 / 77.8 / 78.1 |
| Continued supervision | 0.48889 | 0.49139 | 0.49429 | +0.00540 [-0.00153, +0.01348] | 75.0 / 74.0 / 74.3 |
| Supervised start, exact DP | 0.47724 | 0.47693 | 0.48008 | +0.00284 [-0.00424, +0.01016] | 96.9 / 97.2 / 97.2 |
| Random start, mixed DP | 0.50307 | 0.50687 | 0.50698 | +0.00392 [-0.00443, +0.01386] | 93.1 / 91.7 / 91.7 |
| Random start, terminal DP | 0.50519 | 0.50431 | 0.50575 | +0.00056 [-0.00556, +0.00700] | 93.1 / 93.1 / 93.1 |
| Supervised start, table 16 | 0.47891 | 0.47928 | 0.48070 | +0.00179 [-0.00468, +0.00815] | 96.2 / 96.9 / 96.9 |
| Random start, table 16 | 0.50108 | 0.50525 | 0.50676 | +0.00567 [-0.00148, +0.01382] | 92.7 / 92.0 / 92.0 |
| Supervised start, sparse 16 | 0.49074 | 0.48852 | 0.48909 | -0.00165 [-0.00730, +0.00378] | 97.9 / 97.9 / 97.9 |
| Random start, sparse 16 | 0.49916 | 0.49981 | 0.50032 | +0.00116 [-0.00454, +0.00702] | 94.1 / 93.1 / 93.1 |
| Supervised start, sparse 4 | 0.47363 | 0.47598 | 0.47846 | +0.00484 [-0.00144, +0.01145] | 96.5 / 96.5 / 96.5 |
| Random start, sparse 4 (CPU) | 0.50338 | 0.50162 | 0.50179 | -0.00158 [-0.00681, +0.00379] | 95.8 / 95.5 / 95.5 |

| Paired forecast contrast | Native [95%] | +64 [95%] | +192 [95%] |
|---|---:|---:|---:|
| Known marker pair − Recent only | -0.05237 [-0.07112, -0.03376] | -0.05286 [-0.07079, -0.03508] | -0.05213 [-0.06873, -0.03573] |
| Supervised start, sparse 16 − Supervised start, exact DP | +0.01350 [-0.00387, +0.03184] | +0.01158 [-0.00610, +0.03040] | +0.00901 [-0.00895, +0.02734] |
| Supervised start, sparse 16 − Continued supervision | +0.00185 [-0.01402, +0.01746] | -0.00287 [-0.01925, +0.01346] | -0.00520 [-0.02314, +0.01237] |
| Supervised start, sparse 16 − Supervised start, table 16 | +0.01183 [-0.00025, +0.02396] | +0.00923 [-0.00244, +0.02102] | +0.00839 [-0.00338, +0.02048] |
| Random start, sparse 16 − Random start, mixed DP | -0.00391 [-0.01743, +0.00833] | -0.00706 [-0.02132, +0.00585] | -0.00667 [-0.02061, +0.00600] |
| Random start, sparse 4 (CPU) − Random start, mixed DP | +0.00031 [-0.01036, +0.01115] | -0.00525 [-0.01798, +0.00741] | -0.00519 [-0.01762, +0.00725] |

CPU inference disagreed with the original final subset on 0 of 3168 policy-episode replays at native length. All delay contrasts use the same CPU inference implementation. The original training hardware is listed in the fit report.

Each row averages three seeds and 96 development episodes. Intervals resample 32 paired families 20,000 times after averaging siblings and fitted seeds. They condition on these fits with no multiplicity adjustment. Four-path CPU comparisons also change sampling budget and training hardware. The stationary interval is a test of age and repeated retention decisions. Generalization to new tasks, changing distractors throughout the gap, and physical decision success remain open.
