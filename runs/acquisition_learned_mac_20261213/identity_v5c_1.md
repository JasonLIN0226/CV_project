# Exploratory forecast decomposition · Distractors

[Paired MPS scores](summary_v5c_1.json) · [Per-family values and checks](identity_v5c_1.json)

The greedy selectors kept different pairs at a mixed-weighted rate of 72.6%. The mixed error difference of -0.005815 splits into +0.003376 from distance to the dense forecast and -0.009191 from residual alignment. The paired interval for the total includes zero.

1 of 3 frozen world-model and selector seed pairs (29/127). R uses observed futures for training. I imitates full history. T forecasts from every eligible frame, and Y is the observed future. Within a seed pair both selectors start from the same random weights. They use projected observations, ages and past actions to keep two historical slots. The frozen world model also receives four recent observations and the planned actions.

MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.

Negative differences favor observed-future training. A negative alignment term means that the move from I to R points toward the error correction Y − T on average. The identity describes the saved forecasts. It cannot establish causality, conditional-mean accuracy or physical decision quality.

| Quantity | Mixed | Earlier | Final |
|---|---:|---:|---:|
| Observed training · MSE(R, Y) | 0.662441 [0.632735, 0.693937] | 0.827118 [0.792415, 0.864410] | 0.497764 [0.463038, 0.533015] |
| Imitation training · MSE(I, Y) | 0.668256 [0.637667, 0.700321] | 0.830435 [0.796083, 0.866795] | 0.506076 [0.468957, 0.542868] |
| Full history · MSE(T, Y) | 0.666971 [0.639460, 0.695531] | 0.902442 [0.866150, 0.940500] | 0.431500 [0.396898, 0.467474] |
| MSE(R, T) | 0.120023 [0.101734, 0.138925] | 0.093791 [0.079411, 0.108830] | 0.146256 [0.123312, 0.169677] |
| MSE(I, T) | 0.116647 [0.097240, 0.137263] | 0.089874 [0.074988, 0.105877] | 0.143421 [0.118636, 0.169648] |
| Distance difference · MSE(R, T) − MSE(I, T) | 0.003376 [-0.004327, 0.011176] | 0.003917 [-0.001547, 0.009531] | 0.002835 [-0.009551, 0.014519] |
| Residual alignment · 2〈R − I, T − Y〉 | -0.009191 [-0.018774, -0.001067] | -0.007234 [-0.016642, 0.001816] | -0.011148 [-0.027741, 0.002953] |
| Observed difference · MSE(R, Y) − MSE(I, Y) | -0.005815 [-0.016326, 0.004317] | -0.003317 [-0.010114, 0.003947] | -0.008312 [-0.027655, 0.010150] |
| Squared forecast distance · MSE(R, I) | 0.019913 [0.014367, 0.026349] | 0.016075 [0.011749, 0.020985] | 0.023751 [0.016500, 0.032327] |
| Fraction of different retained pairs | 0.726239 [0.612304, 0.831174] | 0.702478 [0.593451, 0.804124] | 0.750000 [0.625000, 0.864583] |

Forecast errors and inner products average over 5,120 standardized features and both +6 and +12 horizons. Earlier averages valid nonfinal queries within episode. Mixed weights earlier and final equally. Disagreement counts different retained pairs with the same clock weights.

Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 65433. Each of 32 reused development families averages three siblings and the fitted seeds. Intervals condition on these fits and are unadjusted across comparisons.

CPU replay covered 4,572 episode queries. All 192 final retained pairs matched. Largest episode MSE discrepancy was 6.38e-07. Float64 Gram calculations gave a maximum identity residual of 3.33e-15. Independently decoding the forecast component of the cross term differed by at most 1.3e-07. At the final query and 20 clocks earlier the stored full-dimensional targets permit a direct check of both losses and the decomposition, with maximum discrepancy 8.05e-07.
