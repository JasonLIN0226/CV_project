# Interim MPS target comparison · Distractors

[Protocol](protocol.md) · [Paired effects and fit receipts](summary_v5c_2.json)

2 of 3 seed pairs. Both selectors started from the same random weights and trained for 1,350 exact DP updates on Apple MPS. CPU evaluation uses the same frozen world model and observed futures for both arms. No other training hardware enters the estimates.

Lower MSE is better. Negative differences favor observed futures. Mixed averages the final query and the mean over earlier queries, each measured at +6 and +12. Greedy mixed MSE on distractors is primary. Clean, component and stochastic results are secondary.

| Forecast MSE | Observed | Imitation | Observed − imitation [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.660867 | 0.666230 | -0.005363 [-0.014722, +0.003444] |
| Greedy earlier | 0.826233 | 0.829074 | -0.002841 [-0.007890, +0.002254] |
| Greedy final | 0.495502 | 0.503387 | -0.007885 [-0.025921, +0.008999] |
| Stochastic final | 0.495179 | 0.502933 | -0.007754 [-0.025682, +0.008953] |

## Seed pairs

| World model | Selector | Forecast MSE | Observed | Imitation | Difference |
|---:|---:|---|---:|---:|---:|
| 29 | 127 | Greedy mixed | 0.662441 | 0.668256 | -0.005815 |
| 29 | 127 | Greedy earlier | 0.827118 | 0.830435 | -0.003317 |
| 29 | 127 | Greedy final | 0.497764 | 0.506076 | -0.008312 |
| 29 | 127 | Stochastic final | 0.497982 | 0.504986 | -0.007003 |
| 43 | 149 | Greedy mixed | 0.659294 | 0.664205 | -0.004912 |
| 43 | 149 | Greedy earlier | 0.825347 | 0.827714 | -0.002366 |
| 43 | 149 | Greedy final | 0.493240 | 0.500697 | -0.007458 |
| 43 | 149 | Stochastic final | 0.492375 | 0.500881 | -0.008505 |

Paired 95% percentile intervals resample 32 reused development families 20,000 times with seed 65433. Three siblings and all fitted seeds are averaged within family. Intervals condition on these fits and are unadjusted. This study measures forecasts only.
