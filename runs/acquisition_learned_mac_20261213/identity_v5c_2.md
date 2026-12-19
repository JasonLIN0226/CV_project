# Exploratory forecast decomposition · Distractors

[Paired MPS scores](summary_v5c_2.json) · [Per-family values and checks](identity_v5c_2.json)

The greedy selectors kept different pairs at a mixed-weighted rate of 69.8%. The mixed error difference of -0.005363 splits into -0.001071 from distance to the dense forecast and -0.004292 from residual alignment. The paired interval for the total includes zero.

2 of 3 frozen world-model and selector seed pairs (29/127, 43/149). R uses observed futures for training. I imitates full history. T forecasts from every eligible frame, and Y is the observed future. Within a seed pair both selectors start from the same random weights. They use projected observations, ages and past actions to keep two historical slots. The frozen world model also receives four recent observations and the planned actions.

MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.

Negative differences favor observed-future training. A negative alignment term means that the move from I to R points toward the error correction Y − T on average. The identity describes the saved forecasts. It cannot establish causality, conditional-mean accuracy or physical decision quality.

| Quantity | Mixed | Earlier | Final |
|---|---:|---:|---:|
| Observed training · MSE(R, Y) | 0.660867 [0.632784, 0.690455] | 0.826233 [0.795612, 0.858228] | 0.495502 [0.460453, 0.531526] |
| Imitation training · MSE(I, Y) | 0.666230 [0.635856, 0.697493] | 0.829074 [0.797790, 0.861646] | 0.503387 [0.465910, 0.541006] |
| Full history · MSE(T, Y) | 0.680258 [0.650277, 0.711751] | 0.911452 [0.877058, 0.947487] | 0.449065 [0.409569, 0.491858] |
| MSE(R, T) | 0.115840 [0.102287, 0.130391] | 0.091803 [0.081377, 0.102873] | 0.139877 [0.122767, 0.158048] |
| MSE(I, T) | 0.116911 [0.099900, 0.136267] | 0.090551 [0.077988, 0.105005] | 0.143271 [0.121259, 0.167929] |
| Distance difference · MSE(R, T) − MSE(I, T) | -0.001071 [-0.010944, 0.007246] | 0.001251 [-0.005913, 0.007568] | -0.003394 [-0.016951, 0.008099] |
| Residual alignment · 2〈R − I, T − Y〉 | -0.004292 [-0.013207, 0.003647] | -0.004093 [-0.012643, 0.004742] | -0.004491 [-0.016977, 0.006883] |
| Observed difference · MSE(R, Y) − MSE(I, Y) | -0.005363 [-0.014722, 0.003444] | -0.002841 [-0.007890, 0.002254] | -0.007885 [-0.025921, 0.008999] |
| Squared forecast distance · MSE(R, I) | 0.023123 [0.016211, 0.030935] | 0.017960 [0.012996, 0.023665] | 0.028285 [0.019229, 0.038685] |
| Fraction of different retained pairs | 0.697780 [0.609524, 0.781116] | 0.671602 [0.587612, 0.751142] | 0.723958 [0.625000, 0.812500] |

Forecast errors and inner products average over 5,120 standardized features and both +6 and +12 horizons. Earlier averages valid nonfinal queries within episode. Mixed weights earlier and final equally. Disagreement counts different retained pairs with the same clock weights.

Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 65433. Each of 32 reused development families averages three siblings and the fitted seeds. Intervals condition on these fits and are unadjusted across comparisons.

CPU replay covered 9,144 episode queries. All 384 final retained pairs matched. Largest episode MSE discrepancy was 6.62e-07. Float64 Gram calculations gave a maximum identity residual of 3.33e-15. Independently decoding the forecast component of the cross term differed by at most 2.39e-07. At the final query and 20 clocks earlier the stored full-dimensional targets permit a direct check of both losses and the decomposition, with maximum discrepancy 8.66e-07.
