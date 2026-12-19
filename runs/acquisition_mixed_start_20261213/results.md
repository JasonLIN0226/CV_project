# Does exact credit help from the mixed-supervised start?

This post hoc comparison follows the [16-control development panel](../acquisition_sampled_20261213/extended.md). The clean result motivated adding the missing sampled-gradient control. The original decisions stand. [Protocol](protocol.md) · [Contrasts and fit receipts](summary.json)

Both policies start from the same supervised weights and minimize observed-future error under their own later deletions. Exact DP sums over reachable pairs. REINFORCE samples 16 paths per history. Mixed MSE weights the final forecast and mean earlier forecast equally, each averaging +6 and +12. Negative differences favor exact DP.

## Clean

The matched greedy mixed comparison is inconclusive at +0.000425 [-0.004472, +0.005167]. From this start, exact DP had lower mixed error than 16 of 17 controls, higher error than 0 and 1 unresolved comparisons.

| Forecast MSE | Exact | Sampled | Exact − sampled [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.636928 | 0.636502 | +0.000425 [-0.004472, +0.005167] |
| Greedy earlier | 0.800888 | 0.805585 | -0.004697 [-0.011813, +0.002622] |
| Greedy final | 0.472968 | 0.467420 | +0.005548 [-0.004507, +0.015390] |
| Stochastic final | 0.473016 | 0.468443 | +0.004573 [-0.004868, +0.014088] |

Differences below use greedy exact minus sampled MSE.

| World model / selector | Exact mixed | Sampled mixed | Mixed Δ | Earlier Δ | Final Δ | Different final pairs / 96 | Fit seconds exact / sampled |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 / 113 | 0.632254 | 0.637280 | -0.005026 | +0.000178 | -0.010230 | 78 | 79.9 / 88.6 |
| 29 / 127 | 0.650940 | 0.652346 | -0.001406 | +0.001397 | -0.004209 | 69 | 79.9 / 86.8 |
| 43 / 149 | 0.627590 | 0.619882 | +0.007708 | -0.015666 | +0.031082 | 73 | 79.9 / 86.5 |

### Greedy mixed error against 17 trained control configurations

| Observed-future policy | Mixed MSE | Lower | Higher | Unresolved | Policy − new control [95%] |
|---|---:|---:|---:|---:|---:|
| Exact DP · mixed supervision · mixed feedback | 0.636928 | 16 | 0 | 1 | +0.000425 [-0.004472, +0.005167] |
| Exact DP · final supervision · mixed feedback | 0.642830 | 15 | 0 | 2 | +0.006328 [-0.001818, +0.014691] |
| Exact DP · mixed supervision · final feedback | 0.655753 | 6 | 2 | 9 | +0.019250 [+0.013157, +0.025244] |
| Exact DP · final supervision · final feedback | 0.656930 | 5 | 2 | 10 | +0.020428 [+0.013701, +0.027043] |
| Exact DP · random start · final feedback | 0.685854 | 0 | 13 | 4 | +0.049352 [+0.038194, +0.060861] |
| Exact DP · random start · mixed feedback | 0.691744 | 0 | 13 | 4 | +0.055242 [+0.043111, +0.067070] |

## Distractors

The matched greedy mixed comparison is inconclusive at -0.000980 [-0.009108, +0.006685]. From this start, exact DP had lower mixed error than 5 of 17 controls, higher error than 0 and 12 unresolved comparisons.

| Forecast MSE | Exact | Sampled | Exact − sampled [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.653893 | 0.654873 | -0.000980 [-0.009108, +0.006685] |
| Greedy earlier | 0.830543 | 0.830832 | -0.000289 [-0.004054, +0.003652] |
| Greedy final | 0.477243 | 0.478914 | -0.001672 [-0.016792, +0.012127] |
| Stochastic final | 0.475226 | 0.479164 | -0.003938 [-0.016342, +0.007520] |

Differences below use greedy exact minus sampled MSE.

| World model / selector | Exact mixed | Sampled mixed | Mixed Δ | Earlier Δ | Final Δ | Different final pairs / 96 | Fit seconds exact / sampled |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 / 113 | 0.650277 | 0.658507 | -0.008230 | -0.004301 | -0.012158 | 75 | 80.0 / 89.8 |
| 29 / 127 | 0.656034 | 0.656909 | -0.000875 | +0.002789 | -0.004538 | 77 | 79.8 / 87.1 |
| 43 / 149 | 0.655367 | 0.649203 | +0.006164 | +0.000647 | +0.011682 | 87 | 80.2 / 88.2 |

### Greedy mixed error against 17 trained control configurations

| Observed-future policy | Mixed MSE | Lower | Higher | Unresolved | Policy − new control [95%] |
|---|---:|---:|---:|---:|---:|
| Exact DP · mixed supervision · final feedback | 0.652912 | 6 | 0 | 11 | -0.001961 [-0.009203, +0.005828] |
| Exact DP · final supervision · final feedback | 0.653770 | 8 | 0 | 9 | -0.001103 [-0.007739, +0.005882] |
| Exact DP · mixed supervision · mixed feedback | 0.653893 | 5 | 0 | 12 | -0.000980 [-0.009108, +0.006685] |
| Exact DP · final supervision · mixed feedback | 0.656229 | 3 | 0 | 14 | +0.001356 [-0.005748, +0.008482] |
| Exact DP · random start · mixed feedback | 0.665130 | 0 | 8 | 9 | +0.010257 [+0.003408, +0.017632] |
| Exact DP · random start · final feedback | 0.666003 | 0 | 6 | 11 | +0.011130 [+0.002430, +0.020892] |

## Scope and uncertainty

The paired 95% percentile intervals use 20,000 common resamples of 32 reused development families with seed 65433. Three siblings and three matched fits are averaged inside each family. The intervals condition on these fits. They are unadjusted for multiple comparisons or choosing this start after seeing clean results. Lower and higher require an interval excluding zero.

The matched fits each use 110,094,291,763,200 selector linear multiply-accumulates over 1,350 H200 updates after shared supervised training. Both compute all candidate logits. Sampled training adds two verification passes. Each training table covers 60,455,316 pair forecasts at 138,393 queries. Fit times exclude table preparation and supervised initialization. Both use two older slots (1,056 bytes with metadata), four recent frames and zero world-model calls per deletion.

The expanded counts include multiple schedules and starts of the same method. Only the mixed supervision and mixed feedback row shares both the new control's start and loss. PaFu-KV uses different inputs, architecture and compute. The comparisons address logged forecast error. Physical decision quality and independent replication remain open.
