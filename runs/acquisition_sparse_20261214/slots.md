# Why can a policy keep the marker more often and predict less accurately?

This post hoc analysis uses [the same changing distractors](changes_replay.md) and 192 extra decisions. Both slots count as marked when they show two different frames from the three-frame display. Each number averages over 96 episodes and three fitted world models.

| Policy | No marker | Exactly one | Both marked | Final MSE |
|---|---:|---:|---:|---:|
| PaFu-KV write once | 0.3% | 9.0% | 90.6% | 0.50292 |
| PaFu-KV rescore | 3.1% | 18.7% | 78.1% | 0.50575 |
| Random start, sparse 4 (CPU) | 10.1% | 35.1% | 54.9% | 0.50609 |
| Supervised start, sparse 4 (CPU) | 2.8% | 92.4% | 4.9% | 0.47801 |
| Mixed start, full-prefix imitation | 1.7% | 98.3% | 0.0% | 0.47886 |
| Supervised start, exact DP | 4.5% | 95.5% | 0.0% | 0.48044 |
| Supervised start, sparse 16 | 2.8% | 95.1% | 2.1% | 0.48777 |
| Random start, sparse 16 | 6.9% | 30.9% | 62.2% | 0.50197 |
| Supervised start, sparse 4 | 4.5% | 94.8% | 0.7% | 0.47726 |

## Change one slot and repeat the forecast

Where PaFu stores two marked frames, hold one fixed and replace the other. Average both choices of which marked frame to keep. Run the same frozen world model with the same recent frames, planned actions and actual future. A replacement carries its observation, age and incoming action. Sort by time as usual. Negative changes mean lower MSE.

| PaFu control | Double-marker cases | Mask one slot, Δ [95%] | Use the most recent eligible frame, Δ [95%] |
|---|---:|---:|---:|
| PaFu-KV write once | 261 | +0.01847 [+0.01029, +0.02713] | -0.01437 [-0.02607, -0.00279] |
| PaFu-KV rescore | 225 | +0.01848 [+0.00970, +0.02802] | -0.01632 [-0.02840, -0.00458] |

Next require that the other policy retained exactly one marker. Borrow its unmarked frame without changing the retained PaFu marker. Compare this exchange with original PaFu, then with replacing the same slot by the latest eligible frame on the same subset.

| PaFu control | Source of unmarked frame | Cases | Exchange minus PaFu [95%] | Exchange minus latest [95%] |
|---|---|---:|---:|---:|
| PaFu-KV write once | Random start, sparse 4 (CPU) | 91 | -0.00472 [-0.02295, +0.01592] | +0.00385 [-0.00194, +0.01013] |
| PaFu-KV write once | Supervised start, sparse 4 (CPU) | 243 | -0.01904 [-0.03107, -0.00641] | -0.00279 [-0.00729, +0.00131] |
| PaFu-KV write once | Mixed start, full-prefix imitation | 259 | -0.01916 [-0.03185, -0.00579] | -0.00470 [-0.01076, +0.00145] |
| PaFu-KV write once | Supervised start, exact DP | 253 | -0.01826 [-0.02942, -0.00641] | -0.00386 [-0.00787, -0.00028] |
| PaFu-KV write once | Supervised start, sparse 16 | 250 | -0.01713 [-0.02948, -0.00446] | -0.00159 [-0.00507, +0.00193] |
| PaFu-KV write once | Random start, sparse 16 | 71 | -0.01528 [-0.02917, -0.00116] | +0.01092 [+0.00299, +0.01904] |
| PaFu-KV write once | Supervised start, sparse 4 | 250 | -0.01428 [-0.02592, -0.00186] | -0.00043 [-0.00420, +0.00324] |
| PaFu-KV rescore | Random start, sparse 4 (CPU) | 76 | +0.00249 [-0.01756, +0.02337] | +0.00532 [-0.00223, +0.01302] |
| PaFu-KV rescore | Supervised start, sparse 4 (CPU) | 213 | -0.02139 [-0.03305, -0.00917] | -0.00324 [-0.00806, +0.00128] |
| PaFu-KV rescore | Mixed start, full-prefix imitation | 224 | -0.02009 [-0.03233, -0.00776] | -0.00370 [-0.00972, +0.00230] |
| PaFu-KV rescore | Supervised start, exact DP | 221 | -0.01881 [-0.02949, -0.00755] | -0.00271 [-0.00765, +0.00198] |
| PaFu-KV rescore | Supervised start, sparse 16 | 219 | -0.01878 [-0.03105, -0.00630] | -0.00153 [-0.00544, +0.00253] |
| PaFu-KV rescore | Random start, sparse 16 | 66 | -0.01221 [-0.02961, +0.00626] | +0.01602 [+0.00662, +0.02754] |
| PaFu-KV rescore | Supervised start, sparse 4 | 216 | -0.01539 [-0.02736, -0.00280] | +0.00038 [-0.00368, +0.00440] |

These are diagnostic interventions using marker labels and other policies’ stored frames. An online policy could not request a previously discarded observation. The two-column comparisons condition on different events. The latest eligible frame is the one just outside the four-frame recent window. A masked slot changes the input length seen by a world model trained with full histories.

Paired percentile intervals resample the 32 families 20,000 times with seed 65433. Conditional differences divide by the selected count in each draw. Intervals condition on three fits without a multiplicity correction. This measures sensitivity of the frozen forecast to the second slot, leaving the training mechanism and the benefit to physical control open.
