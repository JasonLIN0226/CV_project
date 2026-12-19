# New distractors during the wait

[Analysis plan](changes_plan.md) · [Simulation checks](changes_replay.md) · [Static delay](hold_plan.md)

These are exactly the same simulated pushes and the same delays. Only the extra observations differ. The stationary condition freezes the visual distractor clock. The changing condition draws fresh distractors at every extra step. All selectors were trained on the original shorter episodes.

## 192 extra decisions

| Policy | Marker retention % static → changing | Lost / gained, % of all | Final MSE static → changing | MSE change [95%] |
|---|---:|---:|---:|---:|
| Recent only | — | — | 0.56149 → 0.56149 | +0.00000 [+0.00000, +0.00000] |
| FIFO | 0.0 → 0.0 | 0.0 / 0.0 | 0.64390 → 0.64390 | +0.00000 [+0.00000, +0.00000] |
| Visual diversity | 55.2 → 40.6 | 14.6 / 0.0 | 0.56155 → 0.59222 | +0.03068 [+0.01369, +0.05010] |
| Known marker pair | 100.0 → 100.0 | 0.0 / 0.0 | 0.50935 → 0.50935 | +0.00000 [+0.00000, +0.00000] |
| Same pair, original age | 100.0 → 100.0 | 0.0 / 0.0 | 0.50912 → 0.50912 | +0.00000 [+0.00000, +0.00000] |
| Supervised start | 78.1 → 74.7 | 4.5 / 1.0 | 0.48555 → 0.48973 | +0.00418 [-0.00172, +0.01194] |
| Continued supervision | 74.3 → 71.5 | 3.8 / 1.0 | 0.49429 → 0.49514 | +0.00085 [-0.00769, +0.00875] |
| Supervised start, exact DP | 97.2 → 95.5 | 1.7 / 0.0 | 0.48008 → 0.48044 | +0.00035 [-0.00532, +0.00576] |
| Random start, mixed DP | 91.7 → 79.5 | 12.5 / 0.3 | 0.50698 → 0.52351 | +0.01652 [+0.00430, +0.02901] |
| Random start, terminal DP | 93.1 → 83.7 | 9.4 / 0.0 | 0.50575 → 0.52683 | +0.02108 [+0.00560, +0.03993] |
| Supervised start, table 16 | 96.9 → 95.8 | 1.0 / 0.0 | 0.48070 → 0.47917 | -0.00153 [-0.00530, +0.00251] |
| Random start, table 16 | 92.0 → 87.2 | 5.2 / 0.3 | 0.50676 → 0.50425 | -0.00250 [-0.00835, +0.00322] |
| Supervised start, sparse 16 | 97.9 → 97.2 | 0.7 / 0.0 | 0.48909 → 0.48777 | -0.00132 [-0.00629, +0.00309] |
| Random start, sparse 16 | 93.1 → 93.1 | 0.7 / 0.7 | 0.50032 → 0.50197 | +0.00165 [-0.00353, +0.00795] |
| Supervised start, sparse 4 | 96.5 → 95.5 | 1.0 / 0.0 | 0.47846 → 0.47726 | -0.00120 [-0.00569, +0.00388] |
| Random start, sparse 4 (CPU) | 95.5 → 89.9 | 5.6 / 0.0 | 0.50179 → 0.50609 | +0.00429 [-0.00655, +0.01668] |
| Supervised start, sparse 4 (CPU) | 98.6 → 97.2 | 1.4 / 0.0 | 0.47474 → 0.47801 | +0.00327 [+0.00018, +0.00656] |

| Sparse RL on changing images, minus comparator | Continued supervision [95%] | Exact DP, same start [95%] | Visual diversity [95%] |
|---|---:|---:|---:|
| Random start, sparse 4 (CPU) | +0.01095 [-0.00927, +0.03150] | -0.01742 [-0.03276, -0.00295] | -0.08613 [-0.11305, -0.05792] |
| Supervised start, sparse 4 (CPU) | -0.01713 [-0.03656, +0.00200] | -0.00243 [-0.01813, +0.01313] | -0.11421 [-0.14575, -0.08323] |
| Random start, sparse 16 | +0.00683 [-0.01200, +0.02635] | -0.02153 [-0.03911, -0.00560] | -0.09025 [-0.11988, -0.06000] |
| Supervised start, sparse 4 | -0.01788 [-0.03501, -0.00110] | -0.00317 [-0.01668, +0.01075] | -0.11496 [-0.14827, -0.08211] |
| Supervised start, sparse 16 | -0.00737 [-0.02557, +0.01062] | +0.00733 [-0.00828, +0.02369] | -0.10445 [-0.13885, -0.07120] |

## 64 extra decisions

| Policy | Marker retention % static → changing | Lost / gained, % of all | Final MSE static → changing | MSE change [95%] |
|---|---:|---:|---:|---:|
| Recent only | — | — | 0.56149 → 0.56149 | +0.00000 [+0.00000, +0.00000] |
| FIFO | 0.0 → 0.0 | 0.0 / 0.0 | 0.64390 → 0.64390 | +0.00000 [+0.00000, +0.00000] |
| Visual diversity | 55.2 → 44.8 | 11.5 / 1.0 | 0.56051 → 0.58872 | +0.02821 [+0.00983, +0.04929] |
| Known marker pair | 100.0 → 100.0 | 0.0 / 0.0 | 0.50863 → 0.50863 | +0.00000 [+0.00000, +0.00000] |
| Same pair, original age | 100.0 → 100.0 | 0.0 / 0.0 | 0.50912 → 0.50912 | +0.00000 [+0.00000, +0.00000] |
| Supervised start | 77.8 → 76.7 | 2.1 / 1.0 | 0.48582 → 0.48831 | +0.00249 [-0.00230, +0.00824] |
| Continued supervision | 74.0 → 72.6 | 2.4 / 1.0 | 0.49139 → 0.49149 | +0.00010 [-0.00499, +0.00487] |
| Supervised start, exact DP | 97.2 → 95.8 | 1.4 / 0.0 | 0.47693 → 0.47668 | -0.00025 [-0.00543, +0.00387] |
| Random start, mixed DP | 91.7 → 86.5 | 6.2 / 1.0 | 0.50687 → 0.51484 | +0.00797 [-0.00207, +0.01788] |
| Random start, terminal DP | 93.1 → 87.8 | 5.2 / 0.0 | 0.50431 → 0.51431 | +0.01000 [-0.00394, +0.02618] |
| Supervised start, table 16 | 96.9 → 95.8 | 1.0 / 0.0 | 0.47928 → 0.47829 | -0.00099 [-0.00440, +0.00222] |
| Random start, table 16 | 92.0 → 89.6 | 2.8 / 0.3 | 0.50525 → 0.50360 | -0.00166 [-0.00597, +0.00267] |
| Supervised start, sparse 16 | 97.9 → 97.6 | 0.3 / 0.0 | 0.48852 → 0.48762 | -0.00090 [-0.00466, +0.00254] |
| Random start, sparse 16 | 93.1 → 93.8 | 0.0 / 0.7 | 0.49981 → 0.49802 | -0.00179 [-0.00765, +0.00265] |
| Supervised start, sparse 4 | 96.5 → 95.5 | 1.0 / 0.0 | 0.47598 → 0.47256 | -0.00341 [-0.00729, +0.00063] |
| Random start, sparse 4 (CPU) | 95.5 → 92.7 | 2.8 / 0.0 | 0.50162 → 0.50003 | -0.00160 [-0.00845, +0.00558] |
| Supervised start, sparse 4 (CPU) | 98.6 → 97.6 | 1.0 / 0.0 | 0.47411 → 0.47429 | +0.00018 [-0.00333, +0.00400] |

| Sparse RL on changing images, minus comparator | Continued supervision [95%] | Exact DP, same start [95%] | Visual diversity [95%] |
|---|---:|---:|---:|
| Random start, sparse 4 (CPU) | +0.00854 [-0.01270, +0.02965] | -0.01481 [-0.02947, -0.00022] | -0.08869 [-0.12182, -0.05458] |
| Supervised start, sparse 4 (CPU) | -0.01720 [-0.03415, -0.00004] | -0.00239 [-0.01787, +0.01321] | -0.11442 [-0.14878, -0.08013] |
| Random start, sparse 16 | +0.00653 [-0.01207, +0.02604] | -0.01682 [-0.03153, -0.00317] | -0.09070 [-0.12483, -0.05630] |
| Supervised start, sparse 4 | -0.01892 [-0.03470, -0.00336] | -0.00412 [-0.01726, +0.00995] | -0.11615 [-0.15401, -0.07851] |
| Supervised start, sparse 16 | -0.00387 [-0.02022, +0.01151] | +0.01093 [-0.00404, +0.02727] | -0.10110 [-0.13796, -0.06515] |

Final MSE uses +6 and +12 forecasts at the last query. Lower is better. Lost and gained compare final marker hits across paired conditions. They do not measure later recovery of an evicted image within a run. Differences between RL from scratch and continued supervision also include different initial training and compute. Only the 16-path H200 arms share the original exact DP comparisons’ selector compute.

All intervals use paired resampling of 32 development families, averaging three siblings and three fitted pairs before 20,000 draws at seed 65433. They are conditional on these fits and unadjusted for multiple comparisons. The varying background adds visual interference during a stationary hold. It does not require identifying new physical dynamics or making new control decisions.
