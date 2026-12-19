# Does sparse RL need intermediate feedback?

[Plan](terminal_plan.md) · [Initial exposure](exposure.md) · [Static delay](hold_replay.md)

Both policies start at identical random weights and use four sampled paths per history on CPU. Every query is evaluated. Only the weights on forecast errors change. Both propagate later feedback to all preceding decisions. The terminal policy uses the last forecast exclusively. Mixed feedback splits weight equally between the last forecast and the mean of all previous forecasts.

Deltas are terminal-only training minus mixed training. A positive error difference favors mixed. A negative retention difference favors mixed. Marker hits are percentages and retention differences are in percentage points.

## Clean

| Metric | Terminal training | Mixed training | Paired difference [95%] |
|---|---:|---:|---:|
| Native final MSE | 0.50279 | 0.50595 | -0.00316 [-0.01861, 0.01292] |
| Native earlier MSE | 0.85413 | 0.85101 | 0.00312 [-0.01111, 0.01639] |
| Native mixed MSE | 0.67846 | 0.67848 | -0.00002 [-0.01115, 0.01139] |
| Native marker retained | 92.36 | 92.01 | 0.35 [-5.90, 6.25] |
| +192 static final MSE | 0.50457 | 0.51122 | -0.00665 [-0.02184, 0.00876] |
| +192 static marker retained | 93.06 | 92.01 | 1.04 [-5.21, 6.94] |

Training evaluated 6,628,338 and 5,700,844 memory forecasts on average, respectively, after within-batch sharing. Both sampled the same number of decisions and used the same schedule of 1,350 updates.

## Distractors

| Metric | Terminal training | Mixed training | Paired difference [95%] |
|---|---:|---:|---:|
| Native final MSE | 0.49276 | 0.50338 | -0.01061 [-0.02437, 0.00193] |
| Native earlier MSE | 0.82669 | 0.82826 | -0.00157 [-0.00552, 0.00220] |
| Native mixed MSE | 0.65973 | 0.66582 | -0.00609 [-0.01361, 0.00069] |
| Native marker retained | 95.83 | 95.83 | 0.00 [-3.47, 3.47] |
| +192 static final MSE | 0.49236 | 0.50179 | -0.00943 [-0.02256, 0.00243] |
| +192 static marker retained | 95.83 | 95.49 | 0.35 [-3.12, 3.82] |
| +192 changing final MSE | 0.49787 | 0.50609 | -0.00822 [-0.01779, 0.00135] |
| +192 changing marker retained | 88.89 | 89.93 | -1.04 [-7.64, 5.21] |

Training evaluated 5,168,319 and 5,115,158 memory forecasts on average, respectively, after within-batch sharing. Both sampled the same number of decisions and used the same schedule of 1,350 updates.

Forecast losses average standardized image-feature MSE at +6 and +12. Longer conditions report the final forecast only. Intervals use 20,000 paired draws of 32 families, keeping siblings and all three fits together. These are exploratory, conditional on the fitted seeds and unadjusted for multiple comparisons. An effect of weighting does not identify which intermediate gradients were responsible.
