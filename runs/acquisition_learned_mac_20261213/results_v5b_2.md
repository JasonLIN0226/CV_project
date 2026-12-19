# Interim MPS target comparison · Clean

[Protocol](protocol.md) · [Paired effects and fit receipts](summary_v5b_2.json)

2 of 3 seed pairs. Both selectors started from the same random weights and trained for 1,350 exact DP updates on Apple MPS. CPU evaluation uses the same frozen world model and observed futures for both arms. No other training hardware enters the estimates.

Lower MSE is better. Negative differences favor observed futures. Mixed averages the final query and the mean over earlier queries, each measured at +6 and +12. Greedy mixed MSE on distractors is primary. Clean, component and stochastic results are secondary.

| Forecast MSE | Observed | Imitation | Observed − imitation [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.687028 | 0.660416 | +0.026612 [+0.010470, +0.042176] |
| Greedy earlier | 0.825548 | 0.876989 | -0.051441 [-0.070713, -0.033680] |
| Greedy final | 0.548507 | 0.443843 | +0.104664 [+0.075286, +0.133585] |
| Stochastic final | 0.548926 | 0.444702 | +0.104223 [+0.075285, +0.133109] |

## Seed pairs

| World model | Selector | Forecast MSE | Observed | Imitation | Difference |
|---:|---:|---|---:|---:|---:|
| 29 | 127 | Greedy mixed | 0.698972 | 0.674764 | +0.024208 |
| 29 | 127 | Greedy earlier | 0.853320 | 0.887774 | -0.034454 |
| 29 | 127 | Greedy final | 0.544625 | 0.461755 | +0.082870 |
| 29 | 127 | Stochastic final | 0.545466 | 0.461958 | +0.083509 |
| 43 | 149 | Greedy mixed | 0.675083 | 0.646068 | +0.029016 |
| 43 | 149 | Greedy earlier | 0.797777 | 0.866204 | -0.068427 |
| 43 | 149 | Greedy final | 0.552390 | 0.425931 | +0.126458 |
| 43 | 149 | Stochastic final | 0.552385 | 0.427447 | +0.124938 |

Paired 95% percentile intervals resample 32 reused development families 20,000 times with seed 65433. Three siblings and all fitted seeds are averaged within family. Intervals condition on these fits and are unadjusted. This study measures forecasts only.
