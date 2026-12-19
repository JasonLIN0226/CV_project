# Complete MPS target comparison · Clean

[Protocol](protocol.md) · [Paired effects and fit receipts](summary_v5b_3.json)

3 of 3 seed pairs. Both selectors started from the same random weights and trained for 1,350 exact DP updates on Apple MPS. CPU evaluation uses the same frozen world model and observed futures for both arms. No other training hardware enters the estimates.

Lower MSE is better. Negative differences favor observed futures. Mixed averages the final query and the mean over earlier queries, each measured at +6 and +12. Greedy mixed MSE on distractors is primary. Clean, component and stochastic results are secondary.

| Forecast MSE | Observed | Imitation | Observed − imitation [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.689748 | 0.656554 | +0.033194 [+0.020197, +0.046420] |
| Greedy earlier | 0.829199 | 0.867836 | -0.038637 [-0.055611, -0.020150] |
| Greedy final | 0.550297 | 0.445272 | +0.105025 [+0.081688, +0.126867] |
| Stochastic final | 0.550679 | 0.445389 | +0.105290 [+0.082454, +0.127290] |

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
| 17 | 113 | Greedy mixed | 0.695189 | 0.648830 | +0.046359 |
| 17 | 113 | Greedy earlier | 0.836501 | 0.849530 | -0.013028 |
| 17 | 113 | Greedy final | 0.553876 | 0.448129 | +0.105747 |
| 17 | 113 | Stochastic final | 0.554185 | 0.446761 | +0.107424 |

Paired 95% percentile intervals resample 32 reused development families 20,000 times with seed 65433. Three siblings and all fitted seeds are averaged within family. Intervals condition on these fits and are unadjusted. This study measures forecasts only.
