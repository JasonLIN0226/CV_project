# Exploratory forecast decomposition · Clean

[Paired MPS scores](summary_v5b_2.json) · [Per-family values and checks](identity_v5b_2.json)

The greedy selectors kept different pairs at a mixed-weighted rate of 98.6%. The mixed error difference of +0.026612 splits into +0.112860 from distance to the dense forecast and -0.086248 from residual alignment. The paired interval for the total favors imitation.

2 of 3 frozen world-model and selector seed pairs (29/127, 43/149). R uses observed futures for training. I imitates full history. T forecasts from every eligible frame, and Y is the observed future. Within a seed pair both selectors start from the same random weights. They use projected observations, ages and past actions to keep two historical slots. The frozen world model also receives four recent observations and the planned actions.

MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.

Negative differences favor observed-future training. A negative alignment term means that the move from I to R points toward the error correction Y − T on average. The identity describes the saved forecasts. It cannot establish causality, conditional-mean accuracy or physical decision quality.

| Quantity | Mixed | Earlier | Final |
|---|---:|---:|---:|
| Observed training · MSE(R, Y) | 0.687028 [0.643534, 0.734832] | 0.825548 [0.745721, 0.913240] | 0.548507 [0.510139, 0.588188] |
| Imitation training · MSE(I, Y) | 0.660416 [0.615061, 0.709345] | 0.876989 [0.797119, 0.964138] | 0.443843 [0.408915, 0.480818] |
| Full history · MSE(T, Y) | 0.694063 [0.647669, 0.743194] | 0.955881 [0.878055, 1.040509] | 0.432244 [0.390756, 0.475851] |
| MSE(R, T) | 0.166769 [0.143543, 0.191698] | 0.138806 [0.120235, 0.159155] | 0.194732 [0.166232, 0.225539] |
| MSE(I, T) | 0.053909 [0.048092, 0.060465] | 0.044164 [0.039237, 0.050130] | 0.063653 [0.056678, 0.071473] |
| Distance difference · MSE(R, T) − MSE(I, T) | 0.112860 [0.089427, 0.137985] | 0.094641 [0.075889, 0.114924] | 0.131079 [0.102270, 0.162302] |
| Residual alignment · 2〈R − I, T − Y〉 | -0.086248 [-0.114919, -0.059529] | -0.146082 [-0.180378, -0.113180] | -0.026414 [-0.058683, 0.000596] |
| Observed difference · MSE(R, Y) − MSE(I, Y) | 0.026612 [0.010470, 0.042176] | -0.051441 [-0.070713, -0.033680] | 0.104664 [0.075286, 0.133585] |
| Squared forecast distance · MSE(R, I) | 0.077354 [0.060360, 0.096947] | 0.066816 [0.052961, 0.083459] | 0.087891 [0.067354, 0.111457] |
| Fraction of different retained pairs | 0.986388 [0.977199, 0.992034] | 0.977984 [0.970384, 0.984126] | 0.994792 [0.984375, 1.000000] |

Forecast errors and inner products average over 5,120 standardized features and both +6 and +12 horizons. Earlier averages valid nonfinal queries within episode. Mixed weights earlier and final equally. Disagreement counts different retained pairs with the same clock weights.

Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 65433. Each of 32 reused development families averages three siblings and the fitted seeds. Intervals condition on these fits and are unadjusted across comparisons.

CPU replay covered 9,144 episode queries. All 384 final retained pairs matched. Largest episode MSE discrepancy was 4.32e-07. Float64 Gram calculations gave a maximum identity residual of 4.91e-15. Independently decoding the forecast component of the cross term differed by at most 1.56e-07. At the final query and 20 clocks earlier the stored full-dimensional targets permit a direct check of both losses and the decomposition, with maximum discrepancy 6e-07.
