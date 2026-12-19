# PushT visual supervision audit · v5b · additional

[Estimator definitions and limitations](../signal_protocol.md) · [All paired intervals, per-seed and per-family values](signal_additional.json)

Terminal error averages both horizons. B is error in the family-average forecast. S is target variation within each family. G is the sibling-specific squared-error benefit of making distinct predictions. MSE equals B + S − G. Near measures how often the true sibling is the closest target. A6.cue restricts the full-history reader to two slots.

| Readout | MSE | B | S | G [95% interval] | Near |
|---|---:|---:|---:|---:|---:|
| A5 | 0.611714 | 0.190777 | 0.421006 | +0.000068 [-0.000094, +0.000248] | 0.333 |
| A5.masked | 0.611104 | 0.190098 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A5.cue | 0.612132 | 0.190706 | 0.421006 | -0.000421 [-0.000761, -0.000066] | 0.333 |
| A5.wrong_cue | 0.613317 | 0.190706 | 0.421006 | -0.001605 [-0.001919, -0.001302] | 0.337 |
| A5.wrong_own | 0.612076 | 0.190829 | 0.421006 | -0.000241 [-0.000392, -0.000095] | 0.337 |
| joint_adapter | 0.588954 | 0.204297 | 0.421006 | +0.036349 [+0.018729, +0.056199] | 0.427 |
| joint_adapter.masked | 0.621466 | 0.200461 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| joint_adapter.cue | 0.593680 | 0.209170 | 0.421006 | +0.036496 [+0.019280, +0.055808] | 0.420 |
| joint_adapter.wrong_cue | 0.683063 | 0.209170 | 0.421006 | -0.052887 [-0.079196, -0.030629] | 0.299 |
| joint_adapter.wrong_own | 0.662847 | 0.208518 | 0.421006 | -0.033324 [-0.049436, -0.018964] | 0.337 |
| A7 | 0.589120 | 0.203139 | 0.421006 | +0.035025 [+0.017756, +0.054621] | 0.431 |
| A7.masked | 0.622712 | 0.201706 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A7.cue | 0.593871 | 0.207819 | 0.421006 | +0.034954 [+0.017673, +0.054325] | 0.420 |
| A7.wrong_cue | 0.677884 | 0.207819 | 0.421006 | -0.049059 [-0.074195, -0.027876] | 0.309 |
| A7.wrong_own | 0.662815 | 0.206566 | 0.421006 | -0.035243 [-0.055914, -0.017548] | 0.309 |
| joint_empty | 0.618027 | 0.197022 | 0.421006 | +0.000000 [+0.000000, +0.000000] | 0.333 |

## Forecast differences

Negative MSE differences favor the first history. Positive changes in G indicate a larger gain from making sibling-specific predictions. A wrong history comes from another sibling with identical timestamps.

| Contrast | MSE | B | G |
|---|---:|---:|---:|
| A5 own_minus_masked | +0.000610 [-0.000335, +0.001536] | +0.000678 [-0.000260, +0.001581] | +0.000068 [-0.000094, +0.000248] |
| A5 own_minus_wrong | -0.000361 [-0.000535, -0.000189] | -0.000052 [-0.000131, +0.000031] | +0.000309 [+0.000149, +0.000471] |
| A5 cue_minus_masked | +0.001028 [+0.000095, +0.001899] | +0.000607 [-0.000213, +0.001421] | -0.000421 [-0.000761, -0.000066] |
| A5 cue_minus_wrong | -0.001185 [-0.001756, -0.000627] | +0.000000 [+0.000000, +0.000000] | +0.001185 [+0.000627, +0.001756] |
| joint_adapter own_minus_masked | -0.032512 [-0.054219, -0.012858] | +0.003837 [-0.000713, +0.008286] | +0.036349 [+0.018729, +0.056199] |
| joint_adapter own_minus_wrong | -0.073893 [-0.111776, -0.040188] | -0.004221 [-0.007830, -0.001363] | +0.069672 [+0.038045, +0.105018] |
| joint_adapter cue_minus_masked | -0.027786 [-0.048663, -0.008637] | +0.008710 [+0.003312, +0.014204] | +0.036496 [+0.019280, +0.055808] |
| joint_adapter cue_minus_wrong | -0.089383 [-0.133982, -0.050643] | +0.000000 [+0.000000, +0.000000] | +0.089383 [+0.050643, +0.133982] |
| A7 own_minus_masked | -0.033592 [-0.055383, -0.014033] | +0.001433 [-0.003212, +0.006154] | +0.035025 [+0.017756, +0.054621] |
| A7 own_minus_wrong | -0.073695 [-0.113951, -0.038658] | -0.003427 [-0.006316, -0.000902] | +0.070268 [+0.036217, +0.109537] |
| A7 cue_minus_masked | -0.028840 [-0.050359, -0.009374] | +0.006113 [+0.001017, +0.011474] | +0.034954 [+0.017673, +0.054325] |
| A7 cue_minus_wrong | -0.084013 [-0.127482, -0.046281] | +0.000000 [+0.000000, +0.000000] | +0.084013 [+0.046281, +0.127482] |

## Two-slot pairs

A hit retains any marked frame. A negative hit-minus-miss difference favors cue retention. Uniform and stochastic rates are expectations. Best is the privileged hindsight minimum. A heterogeneous choice of companion frames or age can affect the cue contrasts.

| Reader | Uniform hit | Stochastic hit | Greedy hit | Best hit |
|---|---:|---:|---:|---:|
| A5 | +0.118592 [+0.117040, +0.120111] | +0.605200 [+0.541654, +0.668084] | +0.611111 [+0.545139, +0.677083] | +0.472222 [+0.392361, +0.555556] |
| joint_adapter | +0.118592 [+0.117040, +0.120111] | +0.758298 [+0.711303, +0.805225] | +0.760417 [+0.711806, +0.809028] | +0.538194 [+0.479167, +0.597222] |
| A7 | +0.118592 [+0.117040, +0.120111] | +0.784748 [+0.730953, +0.837057] | +0.784722 [+0.729167, +0.840278] | +0.531250 [+0.461806, +0.597222] |

| Reader | Mean hit − miss | Best hit − miss | Greedy − uniform | Greedy − best |
|---|---:|---:|---:|---:|
| A5 | -0.000347 [-0.000590, -0.000108] | -0.000071 [-0.000408, +0.000244] | -0.000430 [-0.000680, -0.000177] | +0.004777 [+0.004401, +0.005164] |
| joint_adapter | -0.029834 [-0.047141, -0.014550] | -0.020994 [-0.035154, -0.008554] | -0.034805 [-0.054325, -0.017265] | +0.028520 [+0.022136, +0.035846] |
| A7 | -0.030116 [-0.048149, -0.014367] | -0.023131 [-0.038774, -0.009635] | -0.035138 [-0.054663, -0.017852] | +0.026691 [+0.021061, +0.033355] |

Intervals resample 32 physical families, conditional on the fixed reader and selector seeds. These post-fit diagnostics use development data and the action sequence from the recorded episodes.
