# Exploratory forecast decomposition · Clean

[Paired MPS scores](summary_v5b_3.json) · [Per-family values and checks](identity_v5b_3.json)

The greedy selectors kept different pairs at a mixed-weighted rate of 98.8%. The mixed error difference of +0.033194 splits into +0.116786 from distance to the dense forecast and -0.083591 from residual alignment. The paired interval for the total favors imitation.

3 of 3 frozen world-model and selector seed pairs (29/127, 43/149, 17/113). R uses observed futures for training. I imitates full history. T forecasts from every eligible frame, and Y is the observed future. Within a seed pair both selectors start from the same random weights. They use projected observations, ages and past actions to keep two historical slots. The frozen world model also receives four recent observations and the planned actions.

MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.

Negative differences favor observed-future training. A negative alignment term means that the move from I to R points toward the error correction Y − T on average. The identity describes the saved forecasts. It cannot establish causality, conditional-mean accuracy or physical decision quality.

| Quantity | Mixed | Earlier | Final |
|---|---:|---:|---:|
| Observed training · MSE(R, Y) | 0.689748 [0.643245, 0.740820] | 0.829199 [0.746662, 0.919843] | 0.550297 [0.514412, 0.588595] |
| Imitation training · MSE(I, Y) | 0.656554 [0.610186, 0.707853] | 0.867836 [0.787411, 0.956478] | 0.445272 [0.409906, 0.482884] |
| Full history · MSE(T, Y) | 0.690765 [0.644751, 0.740240] | 0.950615 [0.872320, 1.037152] | 0.430916 [0.390316, 0.473196] |
| MSE(R, T) | 0.169913 [0.152775, 0.188031] | 0.143091 [0.128874, 0.158503] | 0.196735 [0.175971, 0.218763] |
| MSE(I, T) | 0.053127 [0.049147, 0.057457] | 0.043430 [0.040053, 0.047332] | 0.062825 [0.057983, 0.068003] |
| Distance difference · MSE(R, T) − MSE(I, T) | 0.116786 [0.099744, 0.135108] | 0.099661 [0.085629, 0.114971] | 0.133910 [0.112952, 0.156333] |
| Residual alignment · 2〈R − I, T − Y〉 | -0.083591 [-0.104905, -0.063701] | -0.138298 [-0.162630, -0.113134] | -0.028885 [-0.056710, -0.006890] |
| Observed difference · MSE(R, Y) − MSE(I, Y) | 0.033194 [0.020197, 0.046420] | -0.038637 [-0.055611, -0.020150] | 0.105025 [0.081688, 0.126867] |
| Squared forecast distance · MSE(R, I) | 0.074248 [0.062119, 0.087853] | 0.064698 [0.054993, 0.075758] | 0.083797 [0.068892, 0.100600] |
| Fraction of different retained pairs | 0.988124 [0.981912, 0.992310] | 0.979721 [0.974252, 0.984745] | 0.996528 [0.989583, 1.000000] |

Forecast errors and inner products average over 5,120 standardized features and both +6 and +12 horizons. Earlier averages valid nonfinal queries within episode. Mixed weights earlier and final equally. Disagreement counts different retained pairs with the same clock weights.

Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 65433. Each of 32 reused development families averages three siblings and the fitted seeds. Intervals condition on these fits and are unadjusted across comparisons.

CPU replay covered 13,716 episode queries. All 576 final retained pairs matched. Largest episode MSE discrepancy was 6.26e-07. Float64 Gram calculations gave a maximum identity residual of 5.11e-15. Independently decoding the forecast component of the cross term differed by at most 1.56e-07. At the final query and 20 clocks earlier the stored full-dimensional targets permit a direct check of both losses and the decomposition, with maximum discrepancy 6e-07.
