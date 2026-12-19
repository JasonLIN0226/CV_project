# Why does final forecast error change after mixed training?

[Target-by-start analysis](start_interaction.md) · [Paired values and checks](terminal_decomposition.json)

Only the final query is scored here. Each matched pair of selectors continued with mixed feedback. R uses observed-future losses, I imitates the full-prefix forecast T, and Y is the observed future. Each policy chooses two historical frames. Four recent observations, planned actions and the frozen A6 world model are shared. T can use every eligible historical frame.

Δ = MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.

A positive Δ favors imitation. A positive distance term means R is farther from T than I is. A negative alignment term means the change from I to R points toward the correction Y − T on average. Each term averages over 5,120 standardized features and horizons +6 and +12. The interaction subtracts the random-start decomposition from each supervised-start decomposition.

## Clean

| Start | R error | I error | Full-history error [95%] | Pairs differ |
|---|---:|---:|---:|---:|
| Random | 0.553280 | 0.443305 | +0.430916 [+0.390316, +0.473196] | 99.0% |
| Final-supervised | 0.483081 | 0.446786 | +0.430916 [+0.390316, +0.473196] | 92.7% |
| Mixed-supervised | 0.472968 | 0.447383 | +0.430916 [+0.390316, +0.473196] | 94.4% |

| Start or interaction | Δ [95%] | Distance term [95%] | Alignment term [95%] |
|---|---:|---:|---:|
| Random | +0.109975 [+0.085005, +0.134084] | +0.146251 [+0.128065, +0.165401] | -0.036276 [-0.064148, -0.014057] |
| Final-supervised | +0.036295 [+0.022982, +0.050802] | +0.043870 [+0.030160, +0.058721] | -0.007574 [-0.018703, +0.003480] |
| Mixed-supervised | +0.025585 [+0.013561, +0.037247] | +0.039894 [+0.028118, +0.052917] | -0.014309 [-0.024600, -0.004138] |
| Final-start interaction | -0.073679 [-0.099663, -0.048049] | -0.102381 [-0.126128, -0.079031] | +0.028702 [+0.007816, +0.054510] |
| Mixed-start interaction | -0.084390 [-0.109553, -0.058139] | -0.106356 [-0.129024, -0.084672] | +0.021967 [-0.001286, +0.050663] |

| Start | World model / selector | Δ | Distance term | Alignment term | Full-history MSE |
|---|---:|---:|---:|---:|---:|
| Random | 17 / 113 | +0.106004 | +0.139676 | -0.033672 | 0.428260 |
| Random | 29 / 127 | +0.108961 | +0.139176 | -0.030215 | 0.436244 |
| Random | 43 / 149 | +0.114960 | +0.159900 | -0.044940 | 0.428243 |
| Final-supervised | 17 / 113 | +0.030281 | +0.031950 | -0.001669 | 0.428260 |
| Final-supervised | 29 / 127 | +0.036533 | +0.044674 | -0.008141 | 0.436244 |
| Final-supervised | 43 / 149 | +0.042072 | +0.054985 | -0.012912 | 0.428243 |
| Mixed-supervised | 17 / 113 | +0.013799 | +0.027884 | -0.014084 | 0.428260 |
| Mixed-supervised | 29 / 127 | +0.018139 | +0.023245 | -0.005107 | 0.436244 |
| Mixed-supervised | 43 / 149 | +0.044817 | +0.068553 | -0.023736 | 0.428243 |

## Distractors

| Start | R error | I error | Full-history error [95%] | Pairs differ |
|---|---:|---:|---:|---:|
| Random | 0.503068 | 0.494949 | +0.460994 [+0.420440, +0.503804] | 62.2% |
| Final-supervised | 0.479719 | 0.471460 | +0.460994 [+0.420440, +0.503804] | 89.9% |
| Mixed-supervised | 0.477242 | 0.473848 | +0.460994 [+0.420440, +0.503804] | 89.2% |

| Start or interaction | Δ [95%] | Distance term [95%] | Alignment term [95%] |
|---|---:|---:|---:|
| Random | +0.008119 [-0.002398, +0.019325] | +0.000938 [-0.014962, +0.013850] | +0.007181 [-0.004519, +0.021936] |
| Final-supervised | +0.008259 [-0.006627, +0.022047] | +0.008484 [+0.000529, +0.016797] | -0.000225 [-0.018904, +0.015004] |
| Mixed-supervised | +0.003395 [-0.010013, +0.016060] | +0.005728 [-0.000144, +0.011076] | -0.002333 [-0.016203, +0.010516] |
| Final-start interaction | +0.000140 [-0.017554, +0.017297] | +0.007546 [-0.008228, +0.025360] | -0.007406 [-0.032435, +0.014050] |
| Mixed-start interaction | -0.004724 [-0.024770, +0.013915] | +0.004790 [-0.009998, +0.022157] | -0.009514 [-0.030107, +0.009542] |

| Start | World model / selector | Δ | Distance term | Alignment term | Full-history MSE |
|---|---:|---:|---:|---:|---:|
| Random | 17 / 113 | +0.019441 | +0.008114 | +0.011327 | 0.484852 |
| Random | 29 / 127 | +0.010181 | -0.001340 | +0.011521 | 0.431500 |
| Random | 43 / 149 | -0.005265 | -0.003959 | -0.001305 | 0.466629 |
| Final-supervised | 17 / 113 | +0.004655 | +0.015137 | -0.010482 | 0.484852 |
| Final-supervised | 29 / 127 | +0.011154 | +0.004394 | +0.006761 | 0.431500 |
| Final-supervised | 43 / 149 | +0.008967 | +0.005922 | +0.003045 | 0.466629 |
| Mixed-supervised | 17 / 113 | +0.001880 | +0.002467 | -0.000587 | 0.484852 |
| Mixed-supervised | 29 / 127 | -0.007332 | +0.006871 | -0.014203 | 0.431500 |
| Mixed-supervised | 43 / 149 | +0.015636 | +0.007845 | +0.007791 | 0.466629 |

## Scope and checks

This exploratory analysis reuses 32 development families in both renderings. Intervals use the same 20,000 paired family resamples with seed 65433 after averaging three siblings and three seed pairs within each family. They condition on these fits and are unadjusted across comparisons. Supervised starts include extra training with observed-future labels.

CPU replay used 3,456 archived H200 final pair selections. The largest absolute error discrepancy against recorded MSE was 2.63e-06, including the full-history forecasts. The maximum decoded identity residual was 8.88e-16. The independent projected calculation differed by at most 7.18e-07. The saved selections were rescored without rerunning the selector trajectories. The decomposition describes realized forecast errors. It cannot establish why training selected those frames, whether the full forecast equals the conditional mean, or how the policies perform on physical actions.
