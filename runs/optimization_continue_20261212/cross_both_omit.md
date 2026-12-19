# PushT continued supervision versus exact DP · Verified historical pairs only

**One missing pair.** For the terminal distractor condition only, all arms omit reader 29 with selector 17 because supervised training did not reproduce the archived checkpoint exactly. Each remaining seed pair has equal weight. Reader seeds 17, 29, 43. Selector seeds 17, 29 and 43. The primary comparison is **B3 minus B0_more** with final-query feedback, using greedy forecast MSE averaged over +6 and +12. Mixed feedback is secondary. A negative difference favors DP. Robot success was not measured.

| Development set | Feedback | B3 minus B0_more, final MSE [95%] | B4 minus B0_more [95%] |
|---|---|---:|---:|
| Clean | Final query only | +0.00058 [-0.00206, +0.00373] | +0.00024 [-0.00223, +0.00274] |
| Distractors | Final query only | +0.00487 [+0.00012, +0.00999] | +0.00387 [-0.00124, +0.00954] |
| Clean | Mixed feedback | -0.01247 [-0.02166, -0.00394] | -0.02475 [-0.03940, -0.01043] |
| Distractors | Mixed feedback | -0.02351 [-0.03513, -0.01295] | -0.03138 [-0.04373, -0.01983] |

All methods use one objective-specific supervised checkpoint (B0) per seed pair. B0_more continues cross-entropy training on its reconstructed final soft-label dataset. B3 optimizes exact expected prediction loss at temperature 1. B4 anneals from 1 to 0.1. All final checkpoints deploy greedily on the same CPU evaluator. The stochastic column uses the final training temperature. Differences include both training targets and state coverage.

A cell favors B3 only when the paired interval lies below zero. Check B3 against unchanged B0 separately, since both continuations can worsen the starting forecast.

Intervals use 20,000 paired resamples of 32 development families. Each family averages three siblings and all matched seeds. Intervals condition on these fits, with no adjustment for multiple comparisons. [Protocol](protocol.md) · [Seed and family details](cross_both_omit.json)

## Clean · Final query only

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.41661 | 0.92053 | 0.66857 | 100.00% | 0.59012 |
| B0_more | 0.41786 | 0.92094 | 0.66940 | 100.00% | 0.59210 |
| B3 | 0.41845 | 0.92200 | 0.67023 | 100.00% | 0.41809 |
| B4 | 0.41810 | 0.92101 | 0.66956 | 100.00% | 0.41814 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | +0.00058 [-0.00206, +0.00373] | +0.00106 [-0.00132, +0.00354] | +0.00082 [-0.00088, +0.00301] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0_more | +0.00024 [-0.00223, +0.00274] | +0.00007 [-0.00242, +0.00263] | +0.00015 [-0.00153, +0.00220] | +0.00000 [+0.00000, +0.00000] |
| B0_more − B0 | +0.00126 [+0.00018, +0.00251] | +0.00041 [-0.00105, +0.00198] | +0.00083 [-0.00003, +0.00173] | +0.00000 [+0.00000, +0.00000] |
| B3 − B0 | +0.00184 [-0.00066, +0.00492] | +0.00147 [-0.00006, +0.00311] | +0.00166 [+0.00017, +0.00371] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0 | +0.00150 [-0.00056, +0.00376] | +0.00048 [-0.00127, +0.00246] | +0.00099 [-0.00041, +0.00285] | +0.00000 [+0.00000, +0.00000] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.17401 [-0.21383, -0.13319] | +0.00158 [-0.00193, +0.00533] | +0.00069 [-0.00181, +0.00345] | +0.00058 [-0.00206, +0.00373] |
| B4 − B0_more | -0.17412 [-0.21349, -0.13357] | +0.00146 [-0.00146, +0.00464] | +0.00046 [-0.00176, +0.00261] | +0.00024 [-0.00223, +0.00274] |

## Distractors · Final query only

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.38292 | 1.13190 | 0.75741 | 99.61% | 0.54496 |
| B0_more | 0.38134 | 1.12880 | 0.75507 | 99.74% | 0.54637 |
| B3 | 0.38621 | 1.14050 | 0.76336 | 100.00% | 0.38593 |
| B4 | 0.38521 | 1.13888 | 0.76204 | 100.00% | 0.38551 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | +0.00487 [+0.00012, +0.00999] | +0.01170 [+0.00786, +0.01552] | +0.00828 [+0.00502, +0.01176] | +0.00260 [+0.00000, +0.00781] |
| B4 − B0_more | +0.00387 [-0.00124, +0.00954] | +0.01008 [+0.00612, +0.01420] | +0.00697 [+0.00358, +0.01062] | +0.00260 [+0.00000, +0.00781] |
| B0_more − B0 | -0.00158 [-0.00483, +0.00192] | -0.00310 [-0.00543, -0.00075] | -0.00234 [-0.00461, +0.00005] | +0.00130 [+0.00000, +0.00391] |
| B3 − B0 | +0.00330 [-0.00168, +0.00937] | +0.00860 [+0.00480, +0.01244] | +0.00595 [+0.00241, +0.01002] | +0.00391 [+0.00000, +0.01042] |
| B4 − B0 | +0.00229 [-0.00344, +0.00882] | +0.00698 [+0.00233, +0.01145] | +0.00464 [+0.00053, +0.00909] | +0.00391 [+0.00000, +0.01042] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.16043 [-0.20280, -0.11848] | +0.00026 [-0.00705, +0.00809] | +0.00370 [-0.00133, +0.00914] | +0.00487 [+0.00012, +0.00999] |
| B4 − B0_more | -0.16090 [-0.20329, -0.11896] | -0.00022 [-0.00791, +0.00800] | +0.00288 [-0.00239, +0.00875] | +0.00387 [-0.00124, +0.00954] |

## Clean · Mixed feedback

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.51470 | 0.77432 | 0.64451 | 55.67% | 0.60970 |
| B0_more | 0.51989 | 0.77051 | 0.64520 | 55.90% | 0.60834 |
| B3 | 0.50742 | 0.77460 | 0.64101 | 60.53% | 0.50747 |
| B4 | 0.49514 | 0.79972 | 0.64743 | 64.24% | 0.49515 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.01247 [-0.02166, -0.00394] | +0.00409 [-0.00807, +0.01630] | -0.00419 [-0.00949, +0.00065] | +0.04630 [+0.01620, +0.07642] |
| B4 − B0_more | -0.02475 [-0.03940, -0.01043] | +0.02920 [+0.01089, +0.05026] | +0.00223 [-0.00386, +0.00936] | +0.08333 [+0.03356, +0.13657] |
| B0_more − B0 | +0.00519 [-0.00169, +0.01245] | -0.00381 [-0.00985, +0.00208] | +0.00069 [-0.00154, +0.00284] | +0.00231 [-0.02199, +0.03009] |
| B3 − B0 | -0.00728 [-0.01612, +0.00163] | +0.00028 [-0.01070, +0.01137] | -0.00350 [-0.00912, +0.00151] | +0.04861 [+0.01389, +0.08449] |
| B4 − B0 | -0.01955 [-0.03607, -0.00268] | +0.02539 [+0.00648, +0.04650] | +0.00292 [-0.00313, +0.00987] | +0.08565 [+0.02778, +0.14815] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.10087 [-0.13562, -0.06557] | -0.01295 [-0.02122, -0.00515] | -0.01252 [-0.02123, -0.00448] | -0.01247 [-0.02166, -0.00394] |
| B4 − B0_more | -0.11431 [-0.14975, -0.07705] | -0.02532 [-0.04034, -0.01069] | -0.02481 [-0.03932, -0.01058] | -0.02475 [-0.03940, -0.01043] |

## Distractors · Mixed feedback

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.42215 | 1.05168 | 0.73692 | 85.30% | 0.55429 |
| B0_more | 0.43013 | 1.04681 | 0.73847 | 81.83% | 0.55383 |
| B3 | 0.40661 | 1.05672 | 0.73166 | 88.89% | 0.40696 |
| B4 | 0.39875 | 1.06940 | 0.73407 | 92.82% | 0.39861 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.02351 [-0.03513, -0.01295] | +0.00991 [+0.00169, +0.01868] | -0.00680 [-0.01029, -0.00318] | +0.07060 [+0.04514, +0.09722] |
| B4 − B0_more | -0.03138 [-0.04373, -0.01983] | +0.02259 [+0.01212, +0.03405] | -0.00439 [-0.00926, +0.00053] | +0.10995 [+0.07407, +0.14815] |
| B0_more − B0 | +0.00798 [-0.00067, +0.01746] | -0.00488 [-0.01130, +0.00153] | +0.00155 [-0.00140, +0.00450] | -0.03472 [-0.06366, -0.00463] |
| B3 − B0 | -0.01554 [-0.02547, -0.00579] | +0.00503 [-0.00248, +0.01247] | -0.00525 [-0.00871, -0.00180] | +0.03588 [+0.00347, +0.06944] |
| B4 − B0 | -0.02340 [-0.03494, -0.01198] | +0.01771 [+0.00794, +0.02868] | -0.00284 [-0.00839, +0.00222] | +0.07523 [+0.03356, +0.11574] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.14687 [-0.18692, -0.10726] | -0.02579 [-0.03878, -0.01408] | -0.02272 [-0.03487, -0.01174] | -0.02351 [-0.03513, -0.01295] |
| B4 − B0_more | -0.15535 [-0.19367, -0.11745] | -0.03381 [-0.04605, -0.02249] | -0.03075 [-0.04249, -0.01966] | -0.03138 [-0.04373, -0.01983] |

## Additional training after B0

The matched budget counts selector linear multiply–accumulates (MACs), within half a supervised pool. It excludes optimizer arithmetic, non-linear operations, cached reader tables and data movement. Each fit verifies its designated B0 checkpoint. B0 training and reconstruction are excluded from additional fit times. Hardware and update counts differ.

| Arm | Training device | Mean updates | Mean selector MACs | Mean seconds |
|---|---|---:|---:|---:|
| B0_more | CPU | 42,055.1 | 110,094,292,129,536 | 446.50 |
| B3 | NVIDIA L40S | 1,350.0 | 110,094,291,763,200 | 155.09 |
| B4 | NVIDIA L40S | 1,350.0 | 110,094,291,763,200 | 154.98 |

Largest absolute change in a greedy final MSE from GPU to CPU scoring was 0.
