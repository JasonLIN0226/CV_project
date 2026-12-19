# PushT visual supervision audit · v5b · initial

[Estimator definitions and limitations](../signal_protocol.md) · [All paired intervals, per-seed and per-family values](signal_initial.json)

Terminal error averages both horizons. B is error in the family-average forecast. S is target variation within each family. G is the sibling-specific squared-error benefit of making distinct predictions. MSE equals B + S − G. Near measures how often the true sibling is the closest target. A6.cue restricts the full-history reader to two slots.

| Readout | MSE | B | S | G [95% interval] | Near |
|---|---:|---:|---:|---:|---:|
| A0 | 0.615466 | 0.194460 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A-empty | 0.615512 | 0.194506 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A4 | 0.614103 | 0.193145 | 0.421006 | +0.000048 [-0.000083, +0.000181] | 0.333 |
| A4.masked | 0.613978 | 0.192972 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A4.cue | 0.614055 | 0.193144 | 0.421006 | +0.000095 [-0.000034, +0.000226] | 0.337 |
| A4.wrong_cue | 0.614482 | 0.193144 | 0.421006 | -0.000333 [-0.000452, -0.000218] | 0.330 |
| A4.wrong_own | 0.614353 | 0.193161 | 0.421006 | -0.000186 [-0.000283, -0.000093] | 0.333 |
| A6 | 0.430916 | 0.218414 | 0.421006 | +0.208504 [+0.163628, +0.249669] | 0.851 |
| A6.masked | 0.654614 | 0.233609 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A6.cue | 0.561384 | 0.232740 | 0.421006 | +0.092362 [+0.075845, +0.108802] | 0.531 |
| A6.wrong_cue | 0.783775 | 0.232740 | 0.421006 | -0.130029 [-0.151552, -0.109783] | 0.233 |
| A6.wrong_own | 1.113458 | 0.218414 | 0.421006 | -0.474038 [-0.528128, -0.420301] | 0.056 |

## Forecast differences

Negative MSE differences favor the first history. Positive changes in G indicate a larger gain from making sibling-specific predictions. A wrong history comes from another sibling with identical timestamps.

| Contrast | MSE | B | G |
|---|---:|---:|---:|
| A4 own_minus_masked | +0.000125 [-0.000153, +0.000406] | +0.000173 [-0.000109, +0.000452] | +0.000048 [-0.000083, +0.000181] |
| A4 own_minus_wrong | -0.000251 [-0.000414, -0.000084] | -0.000016 [-0.000084, +0.000045] | +0.000234 [+0.000085, +0.000382] |
| A4 cue_minus_masked | +0.000077 [-0.000193, +0.000346] | +0.000172 [-0.000067, +0.000412] | +0.000095 [-0.000034, +0.000226] |
| A4 cue_minus_wrong | -0.000428 [-0.000631, -0.000218] | +0.000000 [+0.000000, +0.000000] | +0.000428 [+0.000218, +0.000631] |
| A6 own_minus_masked | -0.223699 [-0.275171, -0.169324] | -0.015195 [-0.031706, +0.001497] | +0.208504 [+0.163628, +0.249669] |
| A6 own_minus_wrong | -0.682542 [-0.762846, -0.602358] | +0.000000 [+0.000000, +0.000000] | +0.682542 [+0.602358, +0.762846] |
| A6 cue_minus_masked | -0.093231 [-0.114858, -0.071177] | -0.000868 [-0.011247, +0.009698] | +0.092362 [+0.075845, +0.108802] |
| A6 cue_minus_wrong | -0.222392 [-0.256996, -0.190023] | +0.000000 [+0.000000, +0.000000] | +0.222392 [+0.190023, +0.256996] |

## Two-slot pairs

A hit retains any marked frame. A negative hit-minus-miss difference favors cue retention. Uniform and stochastic rates are expectations. Best is the privileged hindsight minimum. A heterogeneous choice of companion frames or age can affect the cue contrasts.

| Reader | Uniform hit | Stochastic hit | Greedy hit | Best hit |
|---|---:|---:|---:|---:|
| A4 | +0.118592 [+0.117040, +0.120111] | +0.631160 [+0.569310, +0.691375] | +0.659722 [+0.597222, +0.718750] | +0.340278 [+0.281250, +0.402778] |

| Reader | Mean hit − miss | Best hit − miss | Greedy − uniform | Greedy − best |
|---|---:|---:|---:|---:|
| A4 | -0.000084 [-0.000224, +0.000054] | +0.000407 [+0.000246, +0.000564] | -0.000028 [-0.000187, +0.000132] | +0.002379 [+0.002200, +0.002574] |

Intervals resample 32 physical families, conditional on the fixed reader and selector seeds. These post-fit diagnostics use development data and the action sequence from the recorded episodes.
