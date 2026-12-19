# PushT continued supervision versus exact DP · Verified historical pairs only

**One missing pair.** For the terminal distractor condition only, all arms omit reader 29 with selector 17 because supervised training did not reproduce the archived checkpoint exactly. Each remaining seed pair has equal weight. Reader seeds 17, 29, 43. Selector seeds 17, 29 and 43. The primary comparison is **B3 minus B0_more** with final-query feedback, using greedy forecast MSE averaged over +6 and +12. Mixed feedback is secondary. A negative difference favors DP. Robot success was not measured.

| Development set | Feedback | B3 minus B0_more, final MSE [95%] | B4 minus B0_more [95%] |
|---|---|---:|---:|
| Clean | Final query only | +0.00036 [-0.00256, +0.00364] | +0.00018 [-0.00182, +0.00244] |
| Distractors | Final query only | +0.00496 [+0.00019, +0.01009] | +0.00501 [+0.00017, +0.01018] |
| Clean | Mixed feedback | -0.00192 [-0.00986, +0.00546] | -0.00705 [-0.02319, +0.00864] |
| Distractors | Mixed feedback | -0.02720 [-0.03942, -0.01610] | -0.03629 [-0.04996, -0.02358] |

All methods use one objective-specific supervised checkpoint (B0) per seed pair. B0_more continues cross-entropy training on its reconstructed final soft-label dataset. B3 optimizes exact expected prediction loss at temperature 1. B4 anneals from 1 to 0.1. All final checkpoints deploy greedily on the same CPU evaluator. The stochastic column uses the final training temperature. Differences include both training targets and state coverage.

A cell favors B3 only when the paired interval lies below zero. Check B3 against unchanged B0 separately, since both continuations can worsen the starting forecast.

Intervals use 20,000 paired resamples of 32 development families. Each family averages three siblings and all matched seeds. Intervals condition on these fits, with no adjustment for multiple comparisons. [Protocol](../optimization_continue_20261212/protocol.md) · [Seed and family details](cross_both_omit.json)

## Clean · Final query only

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.41661 | 0.92053 | 0.66857 | 100.00% | 0.59012 |
| B0_more | 0.41786 | 0.92094 | 0.66940 | 100.00% | 0.59210 |
| B3 | 0.41823 | 0.92226 | 0.67024 | 100.00% | 0.41806 |
| B4 | 0.41805 | 0.92259 | 0.67032 | 100.00% | 0.41805 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | +0.00036 [-0.00256, +0.00364] | +0.00132 [-0.00098, +0.00374] | +0.00084 [-0.00089, +0.00307] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0_more | +0.00018 [-0.00182, +0.00244] | +0.00164 [-0.00077, +0.00434] | +0.00091 [-0.00068, +0.00295] | +0.00000 [+0.00000, +0.00000] |
| B0_more − B0 | +0.00126 [+0.00018, +0.00251] | +0.00041 [-0.00105, +0.00198] | +0.00083 [-0.00003, +0.00173] | +0.00000 [+0.00000, +0.00000] |
| B3 − B0 | +0.00162 [-0.00118, +0.00482] | +0.00173 [+0.00021, +0.00338] | +0.00168 [+0.00010, +0.00377] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0 | +0.00144 [-0.00043, +0.00361] | +0.00206 [+0.00038, +0.00410] | +0.00175 [+0.00054, +0.00355] | +0.00000 [+0.00000, +0.00000] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.17404 [-0.21376, -0.13325] | +0.00148 [-0.00198, +0.00514] | +0.00054 [-0.00222, +0.00343] | +0.00036 [-0.00256, +0.00364] |
| B4 − B0_more | -0.17429 [-0.21404, -0.13351] | +0.00128 [-0.00166, +0.00436] | +0.00037 [-0.00144, +0.00223] | +0.00018 [-0.00182, +0.00244] |

## Distractors · Final query only

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.38292 | 1.13190 | 0.75741 | 99.61% | 0.54496 |
| B0_more | 0.38134 | 1.12880 | 0.75507 | 99.74% | 0.54637 |
| B3 | 0.38630 | 1.14053 | 0.76341 | 100.00% | 0.38593 |
| B4 | 0.38635 | 1.14141 | 0.76388 | 100.00% | 0.38612 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | +0.00496 [+0.00019, +0.01009] | +0.01173 [+0.00789, +0.01555] | +0.00834 [+0.00507, +0.01183] | +0.00260 [+0.00000, +0.00781] |
| B4 − B0_more | +0.00501 [+0.00017, +0.01018] | +0.01261 [+0.00848, +0.01695] | +0.00881 [+0.00569, +0.01222] | +0.00260 [+0.00000, +0.00781] |
| B0_more − B0 | -0.00158 [-0.00483, +0.00192] | -0.00310 [-0.00543, -0.00075] | -0.00234 [-0.00461, +0.00005] | +0.00130 [+0.00000, +0.00391] |
| B3 − B0 | +0.00338 [-0.00162, +0.00946] | +0.00863 [+0.00483, +0.01246] | +0.00601 [+0.00247, +0.01008] | +0.00391 [+0.00000, +0.01042] |
| B4 − B0 | +0.00343 [-0.00152, +0.00940] | +0.00951 [+0.00534, +0.01387] | +0.00647 [+0.00294, +0.01060] | +0.00391 [+0.00000, +0.01042] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.16044 [-0.20279, -0.11849] | +0.00023 [-0.00708, +0.00806] | +0.00372 [-0.00133, +0.00917] | +0.00496 [+0.00019, +0.01009] |
| B4 − B0_more | -0.16064 [-0.20284, -0.11864] | -0.00005 [-0.00714, +0.00755] | +0.00348 [-0.00140, +0.00879] | +0.00501 [+0.00017, +0.01018] |

## Clean · Mixed feedback

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.51470 | 0.77432 | 0.64451 | 55.67% | 0.60970 |
| B0_more | 0.51989 | 0.77051 | 0.64520 | 55.90% | 0.60834 |
| B3 | 0.51797 | 0.76610 | 0.64204 | 56.71% | 0.51766 |
| B4 | 0.51284 | 0.78319 | 0.64802 | 58.68% | 0.51274 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.00192 [-0.00986, +0.00546] | -0.00441 [-0.01540, +0.00692] | -0.00317 [-0.00888, +0.00203] | +0.00810 [-0.01736, +0.03588] |
| B4 − B0_more | -0.00705 [-0.02319, +0.00864] | +0.01268 [-0.00526, +0.03273] | +0.00282 [-0.00239, +0.00858] | +0.02778 [-0.02083, +0.07755] |
| B0_more − B0 | +0.00519 [-0.00169, +0.01245] | -0.00381 [-0.00985, +0.00208] | +0.00069 [-0.00154, +0.00284] | +0.00231 [-0.02199, +0.03009] |
| B3 − B0 | +0.00327 [-0.00602, +0.01328] | -0.00822 [-0.01961, +0.00360] | -0.00248 [-0.00867, +0.00294] | +0.01042 [-0.02315, +0.04398] |
| B4 − B0 | -0.00185 [-0.01777, +0.01539] | +0.00887 [-0.00827, +0.02767] | +0.00351 [-0.00146, +0.00887] | +0.03009 [-0.02199, +0.08102] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.09069 [-0.12390, -0.05675] | -0.00149 [-0.00909, +0.00589] | -0.00147 [-0.00917, +0.00593] | -0.00192 [-0.00986, +0.00546] |
| B4 − B0_more | -0.09550 [-0.13003, -0.05993] | -0.00730 [-0.02298, +0.00793] | -0.00723 [-0.02331, +0.00845] | -0.00705 [-0.02319, +0.00864] |

## Distractors · Mixed feedback

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.42215 | 1.05168 | 0.73692 | 85.30% | 0.55429 |
| B0_more | 0.43013 | 1.04681 | 0.73847 | 81.83% | 0.55383 |
| B3 | 0.40293 | 1.06380 | 0.73336 | 90.86% | 0.40333 |
| B4 | 0.39384 | 1.07821 | 0.73603 | 96.41% | 0.39369 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.02720 [-0.03942, -0.01610] | +0.01700 [+0.00722, +0.02714] | -0.00510 [-0.01058, +0.00065] | +0.09028 [+0.06250, +0.11921] |
| B4 − B0_more | -0.03629 [-0.04996, -0.02358] | +0.03141 [+0.02057, +0.04257] | -0.00244 [-0.00812, +0.00314] | +0.14583 [+0.10880, +0.18403] |
| B0_more − B0 | +0.00798 [-0.00067, +0.01746] | -0.00488 [-0.01130, +0.00153] | +0.00155 [-0.00140, +0.00450] | -0.03472 [-0.06366, -0.00463] |
| B3 − B0 | -0.01922 [-0.02981, -0.00890] | +0.01212 [+0.00369, +0.01998] | -0.00355 [-0.00940, +0.00218] | +0.05556 [+0.02662, +0.08449] |
| B4 − B0 | -0.02831 [-0.04111, -0.01583] | +0.02653 [+0.01626, +0.03713] | -0.00089 [-0.00767, +0.00543] | +0.11111 [+0.07523, +0.14815] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.15050 [-0.19086, -0.11016] | -0.02954 [-0.04308, -0.01662] | -0.02657 [-0.03929, -0.01471] | -0.02720 [-0.03942, -0.01610] |
| B4 − B0_more | -0.16031 [-0.19955, -0.12192] | -0.03871 [-0.05208, -0.02615] | -0.03566 [-0.04871, -0.02353] | -0.03629 [-0.04996, -0.02358] |

## Additional training after B0

The matched budget counts selector linear multiply–accumulates (MACs), within half a supervised pool. It excludes optimizer arithmetic, non-linear operations, cached reader tables and data movement. Each fit verifies its designated B0 checkpoint. B0 training and reconstruction are excluded from additional fit times. Hardware and update counts differ.

| Arm | Training device | Mean updates | Mean selector MACs | Mean seconds |
|---|---|---:|---:|---:|
| B0_more | CPU | 42,055.1 | 110,094,292,129,536 | 446.50 |
| B3 | NVIDIA H200 | 1,350.0 | 110,094,291,763,200 | 78.66 |
| B4 | NVIDIA H200 | 1,350.0 | 110,094,291,763,200 | 78.61 |

Largest absolute change in a greedy final MSE from GPU to CPU scoring was 0.
