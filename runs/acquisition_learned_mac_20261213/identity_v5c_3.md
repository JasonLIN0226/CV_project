# Exploratory forecast decomposition · Distractors

[Paired MPS scores](summary_v5c_3.json) · [Per-family values and checks](identity_v5c_3.json)

The greedy selectors kept different pairs at a mixed-weighted rate of 67.6%. The mixed error difference of -0.002759 splits into +0.000165 from distance to the dense forecast and -0.002924 from residual alignment. The paired interval for the total includes zero.

3 of 3 frozen world-model and selector seed pairs (29/127, 43/149, 17/113). R uses observed futures for training. I imitates full history. T forecasts from every eligible frame, and Y is the observed future. Within a seed pair both selectors start from the same random weights. They use projected observations, ages and past actions to keep two historical slots. The frozen world model also receives four recent observations and the planned actions.

MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.

Negative differences favor observed-future training. A negative alignment term means that the move from I to R points toward the error correction Y − T on average. The identity describes the saved forecasts. It cannot establish causality, conditional-mean accuracy or physical decision quality.

| Quantity | Mixed | Earlier | Final |
|---|---:|---:|---:|
| Observed training · MSE(R, Y) | 0.664807 [0.638431, 0.692870] | 0.827676 [0.799975, 0.856837] | 0.501937 [0.466509, 0.539014] |
| Imitation training · MSE(I, Y) | 0.667566 [0.638673, 0.698188] | 0.829324 [0.800843, 0.859220] | 0.505807 [0.467755, 0.546172] |
| Full history · MSE(T, Y) | 0.686282 [0.658263, 0.714882] | 0.911571 [0.879780, 0.944940] | 0.460994 [0.420440, 0.503804] |
| MSE(R, T) | 0.122876 [0.108157, 0.139060] | 0.093480 [0.083310, 0.104549] | 0.152272 [0.132662, 0.174091] |
| MSE(I, T) | 0.122711 [0.106904, 0.140448] | 0.094534 [0.082793, 0.107818] | 0.150888 [0.130585, 0.173564] |
| Distance difference · MSE(R, T) − MSE(I, T) | 0.000165 [-0.009134, 0.008564] | -0.001054 [-0.007681, 0.004723] | 0.001384 [-0.011359, 0.013310] |
| Residual alignment · 2〈R − I, T − Y〉 | -0.002924 [-0.013137, 0.006895] | -0.000593 [-0.008113, 0.007180] | -0.005254 [-0.022611, 0.010498] |
| Observed difference · MSE(R, Y) − MSE(I, Y) | -0.002759 [-0.009871, 0.004283] | -0.001648 [-0.005845, 0.002582] | -0.003870 [-0.018355, 0.010076] |
| Squared forecast distance · MSE(R, I) | 0.025449 [0.018928, 0.032684] | 0.018870 [0.014668, 0.023552] | 0.032028 [0.022759, 0.042722] |
| Fraction of different retained pairs | 0.676071 [0.599805, 0.750640] | 0.647281 [0.577730, 0.715830] | 0.704861 [0.618056, 0.788194] |

Forecast errors and inner products average over 5,120 standardized features and both +6 and +12 horizons. Earlier averages valid nonfinal queries within episode. Mixed weights earlier and final equally. Disagreement counts different retained pairs with the same clock weights.

Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 65433. Each of 32 reused development families averages three siblings and the fitted seeds. Intervals condition on these fits and are unadjusted across comparisons.

CPU replay covered 13,716 episode queries. All 576 final retained pairs matched. Largest episode MSE discrepancy was 6.62e-07. Float64 Gram calculations gave a maximum identity residual of 3.33e-15. Independently decoding the forecast component of the cross term differed by at most 2.39e-07. At the final query and 20 clocks earlier the stored full-dimensional targets permit a direct check of both losses and the decomposition, with maximum discrepancy 8.66e-07.
