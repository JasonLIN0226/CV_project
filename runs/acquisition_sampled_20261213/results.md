# Complete PushT comparison of exact and sampled policy gradients

[Protocol](protocol.md) · [Seed estimates and fit receipts](summary.json)

3 of 3 seed pairs. The primary outcome is greedy mixed forecast MSE on distractors from a random start. Negative differences favor exact DP. Other comparisons are secondary.

The primary comparison is inconclusive at +0.001194 [-0.002872, +0.005905].

Both methods train on the observed future using the same frozen A6 world model and evaluate the last checkpoint. Mixed MSE averages the final query and mean earlier query equally. Each query averages standardized feature MSE at +6 and +12. Stochastic final MSE integrates the fitted policy at temperature one. This study measures forecasting on logged trajectories.

Paired 95% percentile intervals resample 32 development families using 20,000 common draws with seed 65433. Each family averages its three siblings and all fitted seed pairs. Intervals condition on the fits and are unadjusted across comparisons.

## Distractors

| Start | Forecast MSE | Exact | Sampled | Exact − sampled [95%] |
|---|---|---:|---:|---:|
| Random | Greedy mixed | 0.665130 | 0.663936 | +0.001194 [-0.002872, +0.005905] |
| Random | Greedy earlier | 0.827192 | 0.826790 | +0.000402 [-0.003136, +0.004116] |
| Random | Greedy final | 0.503068 | 0.501083 | +0.001986 [-0.005310, +0.010195] |
| Random | Stochastic final | 0.502961 | 0.500904 | +0.002057 [-0.005054, +0.010097] |
| Final supervision | Greedy mixed | 0.656229 | 0.655700 | +0.000530 [-0.004155, +0.005116] |
| Final supervision | Greedy earlier | 0.832740 | 0.833777 | -0.001037 [-0.003930, +0.001856] |
| Final supervision | Greedy final | 0.479719 | 0.477622 | +0.002097 [-0.007952, +0.011834] |
| Final supervision | Stochastic final | 0.478148 | 0.477302 | +0.000846 [-0.007864, +0.009282] |

### Greedy mixed MSE and selector training time

| World model | Selector | Start | Exact | Sampled | Difference | Seconds exact / sampled |
|---:|---:|---|---:|---:|---:|---:|
| 17 | 113 | Random | 0.676050 | 0.671344 | +0.004705 | 79.9 / 87.5 |
| 17 | 113 | Final supervision | 0.653244 | 0.651936 | +0.001308 | 80.1 / 80.8 |
| 29 | 127 | Random | 0.662677 | 0.663083 | -0.000406 | 79.9 / 86.7 |
| 29 | 127 | Final supervision | 0.654003 | 0.659211 | -0.005208 | 79.9 / 80.6 |
| 43 | 149 | Random | 0.656664 | 0.657382 | -0.000718 | 79.9 / 87.3 |
| 43 | 149 | Final supervision | 0.661441 | 0.655952 | +0.005488 | 79.9 / 80.5 |

Each training table contains 60,455,316 pair forecasts across 138,393 queries. Average preparation took 5.4 s for random-start DP, 5.4 s for supervised-start DP and 5.5 s for the shared sampled table. The shared supervised start added 39.2 s on average.

## Clean

| Start | Forecast MSE | Exact | Sampled | Exact − sampled [95%] |
|---|---|---:|---:|---:|
| Random | Greedy mixed | 0.691744 | 0.685029 | +0.006715 [-0.003048, +0.016000] |
| Random | Greedy earlier | 0.830209 | 0.827043 | +0.003166 [-0.010421, +0.015320] |
| Random | Greedy final | 0.553280 | 0.543016 | +0.010264 [-0.005517, +0.026409] |
| Random | Stochastic final | 0.553580 | 0.542979 | +0.010601 [-0.005284, +0.026866] |
| Final supervision | Greedy mixed | 0.642830 | 0.645066 | -0.002235 [-0.010402, +0.005580] |
| Final supervision | Greedy earlier | 0.802579 | 0.806447 | -0.003868 [-0.012471, +0.003823] |
| Final supervision | Greedy final | 0.483081 | 0.483684 | -0.000603 [-0.017878, +0.015696] |
| Final supervision | Stochastic final | 0.480221 | 0.481399 | -0.001177 [-0.015518, +0.012104] |

### Greedy mixed MSE and selector training time

| World model | Selector | Start | Exact | Sampled | Difference | Seconds exact / sampled |
|---:|---:|---|---:|---:|---:|---:|
| 17 | 113 | Random | 0.690446 | 0.690065 | +0.000381 | 80.0 / 87.7 |
| 17 | 113 | Final supervision | 0.643530 | 0.640592 | +0.002938 | 79.9 / 80.6 |
| 29 | 127 | Random | 0.712461 | 0.712763 | -0.000303 | 79.8 / 88.1 |
| 29 | 127 | Final supervision | 0.658576 | 0.660223 | -0.001648 | 80.0 / 80.4 |
| 43 | 149 | Random | 0.672326 | 0.652260 | +0.020066 | 79.9 / 87.1 |
| 43 | 149 | Final supervision | 0.626385 | 0.634382 | -0.007997 | 80.1 / 80.7 |

Each training table contains 60,455,316 pair forecasts across 138,393 queries. Average preparation took 5.5 s for random-start DP, 5.5 s for supervised-start DP and 5.4 s for the shared sampled table. The shared supervised start added 38.9 s on average.

## Matched training and deployment

Both methods use 1,350 updates and 110,094,291,763,200 selector linear multiply-accumulates per fit on H200. They compute the same exhaustive selector logits. The sampled estimator follows 16 independent paths per training history and uses the other paths’ mean remaining cost as a baseline. This matches network work while sampling and backward operations can differ. Both policies keep two historical slots (1,056 bytes with metadata) plus four recent frames and use zero world-model calls per eviction. No new simulator interactions were required.
