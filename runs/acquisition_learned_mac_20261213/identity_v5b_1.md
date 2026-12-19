# Exploratory forecast decomposition · Clean

[Paired MPS scores](summary_v5b_1.json) · [Per-family values and checks](identity_v5b_1.json)

The greedy selectors kept different pairs at a mixed-weighted rate of 98.2%. The mixed error difference of +0.024208 splits into +0.098134 from distance to the dense forecast and -0.073926 from residual alignment. The paired interval for the total includes zero.

1 of 3 frozen world-model and selector seed pairs (29/127). R uses observed futures for training. I imitates full history. T forecasts from every eligible frame, and Y is the observed future. Within a seed pair both selectors start from the same random weights. They use projected observations, ages and past actions to keep two historical slots. The frozen world model also receives four recent observations and the planned actions.

MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.

Negative differences favor observed-future training. A negative alignment term means that the move from I to R points toward the error correction Y − T on average. The identity describes the saved forecasts. It cannot establish causality, conditional-mean accuracy or physical decision quality.

| Quantity | Mixed | Earlier | Final |
|---|---:|---:|---:|
| Observed training · MSE(R, Y) | 0.698972 [0.648038, 0.755166] | 0.853320 [0.766397, 0.950723] | 0.544625 [0.505078, 0.584259] |
| Imitation training · MSE(I, Y) | 0.674764 [0.624235, 0.729357] | 0.887774 [0.803139, 0.980848] | 0.461755 [0.419862, 0.508278] |
| Full history · MSE(T, Y) | 0.696597 [0.647706, 0.747856] | 0.956951 [0.876251, 1.044874] | 0.436244 [0.394676, 0.479907] |
| MSE(R, T) | 0.152086 [0.126921, 0.177982] | 0.129314 [0.108918, 0.150701] | 0.174858 [0.144337, 0.206048] |
| MSE(I, T) | 0.053952 [0.045870, 0.062955] | 0.044708 [0.037601, 0.053347] | 0.063197 [0.053922, 0.073085] |
| Distance difference · MSE(R, T) − MSE(I, T) | 0.098134 [0.072875, 0.123109] | 0.084606 [0.063245, 0.105255] | 0.111661 [0.081753, 0.141601] |
| Residual alignment · 2〈R − I, T − Y〉 | -0.073926 [-0.112632, -0.036078] | -0.119061 [-0.158114, -0.080804] | -0.028791 [-0.073546, 0.014401] |
| Observed difference · MSE(R, Y) − MSE(I, Y) | 0.024208 [-0.001762, 0.048737] | -0.034454 [-0.060987, -0.010443] | 0.082870 [0.047549, 0.117721] |
| Squared forecast distance · MSE(R, I) | 0.072073 [0.053728, 0.095123] | 0.063916 [0.048045, 0.085101] | 0.080231 [0.059021, 0.105570] |
| Fraction of different retained pairs | 0.982350 [0.963771, 0.993476] | 0.975117 [0.959130, 0.986958] | 0.989583 [0.968750, 1.000000] |

Forecast errors and inner products average over 5,120 standardized features and both +6 and +12 horizons. Earlier averages valid nonfinal queries within episode. Mixed weights earlier and final equally. Disagreement counts different retained pairs with the same clock weights.

Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 65433. Each of 32 reused development families averages three siblings and the fitted seeds. Intervals condition on these fits and are unadjusted across comparisons.

CPU replay covered 4,572 episode queries. All 192 final retained pairs matched. Largest episode MSE discrepancy was 4.15e-07. Float64 Gram calculations gave a maximum identity residual of 4.08e-15. Independently decoding the forecast component of the cross term differed by at most 9.61e-08. At the final query and 20 clocks earlier the stored full-dimensional targets permit a direct check of both losses and the decomposition, with maximum discrepancy 5.47e-07.
