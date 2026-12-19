# Matched local PushT continuations

[Design](../protocol.md) · [All paired effects, seeds and costs](summary_first.json)

Development only. Local training device `mps`. Frozen world-model and selector seeds (17, 113). The reported contrasts use the same 32 families in both renderings, analyzed separately. All three siblings and the listed seeds stay together in each of 20,000 paired family bootstrap draws. The 95% intervals condition on those fits and are unadjusted.

Lower standardized +6 and +12 MSE is better. Positive CE − DP favors exact DP. Positive start − DP indicates improvement over the unchanged supervised start. Mixed weights the final query and the mean of all earlier queries equally. This report uses no annotated cue positions and includes no cluster-trained continuations.

## Clean

The joint transfer criterion failed.

| Start | Feedback | Start | CE | DP | CE − DP [95%] | Start − DP [95%] | Start − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.459709 | 0.466175 | 0.457289 | +0.008886 [-0.016662, +0.032736] | +0.002420 [-0.015064, +0.019529] | -0.006466 [-0.025807, +0.010219] |
| terminal | mixed | 0.459709 | 0.479198 | 0.476818 | +0.002380 [-0.022910, +0.029579] | -0.017109 [-0.033787, -0.000543] | -0.019489 [-0.045173, +0.003211] |
| mixed | terminal | 0.451426 | 0.459801 | 0.443362 | +0.016438 [-0.001560, +0.034302] | +0.008064 [-0.006549, +0.024174] | -0.008375 [-0.024402, +0.006258] |
| mixed | mixed | 0.451426 | 0.464427 | 0.471449 | -0.007022 [-0.026954, +0.015032] | -0.020023 [-0.036191, -0.004591] | -0.013001 [-0.028987, +0.001261] |

### Changes in the DP advantage from final to mixed

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | -0.006506 [-0.045845, +0.035371] | +0.038369 [+0.016357, +0.060505] | +0.015932 [-0.005254, +0.039852] |
| Switch feedback after mixed start | -0.023461 [-0.048311, +0.002653] | +0.022159 [-0.010874, +0.051534] | -0.000651 [-0.022118, +0.020037] |
| Switch start for final feedback | +0.007553 [-0.017446, +0.034288] | +0.009085 [-0.004713, +0.024952] | +0.008319 [-0.007819, +0.027359] |
| Switch start for mixed feedback | -0.009402 [-0.042982, +0.024983] | -0.007125 [-0.037409, +0.019903] | -0.008263 [-0.031259, +0.013543] |
| Feedback effect averaged over starts | -0.014983 [-0.037467, +0.009075] | +0.030264 [+0.006584, +0.052322] | +0.007641 [-0.008456, +0.023423] |
| Start effect averaged over feedback schedules | -0.000925 [-0.018311, +0.016180] | +0.000980 [-0.017081, +0.018223] | +0.000028 [-0.013827, +0.013192] |
| Feedback effect at mixed start minus that at final start | -0.016955 [-0.067121, +0.032131] | -0.016210 [-0.046040, +0.012016] | -0.016582 [-0.046786, +0.012366] |

### Combined and earlier losses

| Start | Feedback | Mixed CE − DP | Mixed start − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.012501 [-0.005535, +0.029588] | +0.008210 [-0.004782, +0.021752] | +0.016116 [-0.001437, +0.037163] |
| terminal | mixed | +0.028433 [+0.013243, +0.046105] | +0.018665 [+0.007442, +0.029596] | +0.054485 [+0.031992, +0.078204] |
| mixed | terminal | +0.020820 [+0.009202, +0.033263] | +0.006802 [-0.001985, +0.015367] | +0.025201 [+0.006280, +0.047661] |
| mixed | mixed | +0.020169 [+0.005406, +0.037233] | +0.009310 [-0.001438, +0.019877] | +0.047361 [+0.023572, +0.074311] |

Terminal warm DP minus cold DP on final MSE was -0.096713 [-0.131353, -0.062708]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Scores and training costs

| Arm | Final | Early | Mixed | Stochastic final | Updates | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.554002 | 0.846040 | 0.700021 | 0.554419 | 1350 | 1007.7 |
| terminal_B0 | 0.459709 | 0.865350 | 0.662529 | 0.667589 | 19410 | 72.2 |
| mixed_B0 | 0.451426 | 0.849305 | 0.650365 | 0.668100 | 19410 | 52.9 |
| terminal_terminal_CE | 0.466175 | 0.867466 | 0.666820 | 0.670245 | 41906 | 135.2 |
| terminal_terminal_DP | 0.457289 | 0.851350 | 0.654320 | 0.457014 | 1350 | 1083.4 |
| terminal_mixed_CE | 0.479198 | 0.865395 | 0.672296 | 0.672483 | 41906 | 138.2 |
| terminal_mixed_DP | 0.476818 | 0.810910 | 0.643864 | 0.474096 | 1350 | 1040.3 |
| mixed_terminal_CE | 0.459801 | 0.868966 | 0.664383 | 0.671000 | 41906 | 98.2 |
| mixed_terminal_DP | 0.443362 | 0.843764 | 0.643563 | 0.444425 | 1350 | 1022.7 |
| mixed_mixed_CE | 0.464427 | 0.858023 | 0.661225 | 0.670590 | 41906 | 100.1 |
| mixed_mixed_DP | 0.471449 | 0.810662 | 0.641056 | 0.470850 | 1350 | 1006.4 |

## Distractors

The joint transfer criterion failed.

| Start | Feedback | Start | CE | DP | CE − DP [95%] | Start − DP [95%] | Start − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.499830 | 0.485809 | 0.475905 | +0.009904 [-0.021360, +0.043302] | +0.023925 [-0.004361, +0.057142] | +0.014021 [-0.016338, +0.047834] |
| terminal | mixed | 0.499830 | 0.480329 | 0.478729 | +0.001600 [-0.030785, +0.034869] | +0.021101 [-0.010670, +0.056901] | +0.019501 [-0.020927, +0.060743] |
| mixed | terminal | 0.496456 | 0.482352 | 0.463984 | +0.018369 [-0.013201, +0.052190] | +0.032472 [+0.004839, +0.061888] | +0.014104 [-0.017740, +0.045284] |
| mixed | mixed | 0.496456 | 0.474874 | 0.499494 | -0.024620 [-0.047900, -0.002037] | -0.003038 [-0.027836, +0.022936] | +0.021582 [-0.002893, +0.046799] |

### Changes in the DP advantage from final to mixed

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | -0.008304 [-0.043717, +0.026439] | +0.003829 [-0.006671, +0.013322] | -0.002237 [-0.019875, +0.015120] |
| Switch feedback after mixed start | -0.042989 [-0.075564, -0.010373] | +0.003791 [-0.005072, +0.012524] | -0.019599 [-0.036138, -0.003827] |
| Switch start for final feedback | +0.008465 [-0.040329, +0.052727] | -0.006388 [-0.016484, +0.004393] | +0.001038 [-0.021378, +0.022359] |
| Switch start for mixed feedback | -0.026220 [-0.055792, +0.005028] | -0.006426 [-0.016252, +0.003431] | -0.016323 [-0.031905, -0.000134] |
| Feedback effect averaged over starts | -0.025646 [-0.049772, -0.003373] | +0.003810 [-0.002795, +0.010465] | -0.010918 [-0.023274, +0.000487] |
| Start effect averaged over feedback schedules | -0.008878 [-0.039901, +0.020680] | -0.006407 [-0.013796, +0.001371] | -0.007642 [-0.022604, +0.007135] |
| Feedback effect at mixed start minus that at final start | -0.034685 [-0.083866, +0.014781] | -0.000038 [-0.013219, +0.013744] | -0.017362 [-0.041765, +0.006282] |

### Combined and earlier losses

| Start | Feedback | Mixed CE − DP | Mixed start − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.002831 [-0.013407, +0.018999] | +0.008920 [-0.005018, +0.024171] | -0.004242 [-0.014279, +0.005112] |
| terminal | mixed | +0.000593 [-0.015851, +0.017507] | +0.011111 [-0.005120, +0.029109] | -0.000413 [-0.011864, +0.010389] |
| mixed | terminal | +0.003869 [-0.012412, +0.020930] | +0.013829 [-0.000833, +0.029376] | -0.010631 [-0.019386, -0.002387] |
| mixed | mixed | -0.015730 [-0.030567, -0.002084] | -0.003097 [-0.017057, +0.011383] | -0.006839 [-0.017104, +0.001790] |

Terminal warm DP minus cold DP on final MSE was -0.035936 [-0.063928, -0.008705]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Scores and training costs

| Arm | Final | Early | Mixed | Stochastic final | Updates | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.511841 | 0.834705 | 0.673273 | 0.511847 | 1350 | 1028.5 |
| terminal_B0 | 0.499830 | 0.832515 | 0.666172 | 0.646341 | 19410 | 50.9 |
| mixed_B0 | 0.496456 | 0.830145 | 0.663300 | 0.648202 | 19410 | 52.2 |
| terminal_terminal_CE | 0.485809 | 0.834357 | 0.660083 | 0.646610 | 41906 | 97.0 |
| terminal_terminal_DP | 0.475905 | 0.838599 | 0.657252 | 0.474303 | 1350 | 1018.5 |
| terminal_mixed_CE | 0.480329 | 0.830981 | 0.655655 | 0.647594 | 41906 | 100.8 |
| terminal_mixed_DP | 0.478729 | 0.831394 | 0.655061 | 0.480124 | 1350 | 1017.9 |
| mixed_terminal_CE | 0.482352 | 0.824329 | 0.653341 | 0.646712 | 41906 | 99.9 |
| mixed_terminal_DP | 0.463984 | 0.834959 | 0.649471 | 0.468420 | 1350 | 1022.1 |
| mixed_mixed_CE | 0.474874 | 0.826461 | 0.650668 | 0.648098 | 41906 | 103.8 |
| mixed_mixed_DP | 0.499494 | 0.833300 | 0.666397 | 0.493114 | 1350 | 1025.6 |
