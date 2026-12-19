# All trained A6 controls including sampled policy gradients

This exploratory comparison extends the [original 14-control table](../acquisition_learned_20261213/results.md) with two [sampled-gradient fits](results.md). The original decision rules remain fixed. There are 16 control configurations, including multiple starts and schedules of the same methods.

Greedy mixed MSE averages the mean earlier forecast and the final forecast equally. Both use +6 and +12 feature error. Each arm uses two retained and four recent frames. PaFu-KV differs in causal inputs, architecture and training compute. Imitation uses full-prefix forecasts as labels. Supervised starts have prior observed-future information. All rows reuse 32 development families. See [all paired contrasts](extended.json).

## Distractors

| Observed-future policy | Mixed MSE | Lower | Higher | Unresolved |
|---|---:|---:|---:|---:|
| Exact DP · mixed supervision · final feedback | 0.652912 | 6 | 0 | 10 |
| Exact DP · final supervision · final feedback | 0.653770 | 8 | 0 | 8 |
| Exact DP · mixed supervision · mixed feedback | 0.653893 | 5 | 0 | 11 |
| Exact DP · final supervision · mixed feedback | 0.656229 | 3 | 0 | 13 |
| Exact DP · random start · mixed feedback | 0.665130 | 0 | 7 | 9 |
| Exact DP · random start · final feedback | 0.666003 | 0 | 5 | 11 |

The prespecified reference uses final supervision followed by mixed, observed-future DP. Negative differences favor the reference.

| Control | Mixed MSE | Reference − control [95%] |
|---|---:|---:|
| Imitation · final supervision · final feedback | 0.652103 | +0.004127 [-0.003494, +0.011195] |
| Continued supervision · mixed supervision · final feedback | 0.652850 | +0.003379 [-0.003575, +0.010567] |
| Imitation · mixed supervision · final feedback | 0.654570 | +0.001659 [-0.006581, +0.009460] |
| Imitation · mixed supervision · mixed feedback | 0.655008 | +0.001221 [-0.007945, +0.010420] |
| Imitation · final supervision · mixed feedback | 0.655060 | +0.001170 [-0.008211, +0.009484] |
| Sampled gradient · final supervision · mixed feedback | 0.655700 | +0.000530 [-0.004155, +0.005116] |
| Mixed supervision | 0.656762 | -0.000533 [-0.008606, +0.007499] |
| Continued supervision · mixed supervision · mixed feedback | 0.657326 | -0.001097 [-0.007841, +0.005185] |
| Continued supervision · final supervision · final feedback | 0.659638 | -0.003409 [-0.011643, +0.004122] |
| Imitation · random start · mixed feedback | 0.661896 | -0.005667 [-0.013742, +0.002757] |
| Continued supervision · final supervision · mixed feedback | 0.663015 | -0.006786 [-0.014401, +0.000988] |
| Sampled gradient · random start · mixed feedback | 0.663936 | -0.007707 [-0.016026, +0.001376] |
| Imitation · random start · final feedback | 0.664020 | -0.007790 [-0.016870, +0.001755] |
| Final supervision | 0.665115 | -0.008886 [-0.017386, -0.000752] |
| PaFu-KV write-once | 0.665266 | -0.009037 [-0.017727, -0.000079] |
| PaFu-KV rescoring | 0.667055 | -0.010825 [-0.019438, -0.002005] |

## Clean

| Observed-future policy | Mixed MSE | Lower | Higher | Unresolved |
|---|---:|---:|---:|---:|
| Exact DP · mixed supervision · mixed feedback | 0.636928 | 16 | 0 | 0 |
| Exact DP · final supervision · mixed feedback | 0.642830 | 15 | 0 | 1 |
| Exact DP · mixed supervision · final feedback | 0.655753 | 6 | 1 | 9 |
| Exact DP · final supervision · final feedback | 0.656930 | 5 | 1 | 10 |
| Exact DP · random start · final feedback | 0.685854 | 0 | 12 | 4 |
| Exact DP · random start · mixed feedback | 0.691744 | 0 | 12 | 4 |

The prespecified reference uses final supervision followed by mixed, observed-future DP. Negative differences favor the reference.

| Control | Mixed MSE | Reference − control [95%] |
|---|---:|---:|
| Sampled gradient · final supervision · mixed feedback | 0.645066 | -0.002235 [-0.010402, +0.005580] |
| Imitation · mixed supervision · final feedback | 0.654445 | -0.011615 [-0.020632, -0.002500] |
| Mixed supervision | 0.654452 | -0.011622 [-0.021137, -0.001639] |
| Imitation · mixed supervision · mixed feedback | 0.655076 | -0.012246 [-0.021001, -0.003224] |
| Imitation · random start · mixed feedback | 0.656134 | -0.013304 [-0.023655, -0.002389] |
| Imitation · final supervision · mixed feedback | 0.656608 | -0.013778 [-0.023014, -0.004537] |
| Continued supervision · final supervision · mixed feedback | 0.657429 | -0.014599 [-0.022942, -0.006434] |
| Imitation · final supervision · final feedback | 0.657776 | -0.014946 [-0.024557, -0.005023] |
| Continued supervision · mixed supervision · mixed feedback | 0.660066 | -0.017236 [-0.028646, -0.006053] |
| Continued supervision · mixed supervision · final feedback | 0.662304 | -0.019474 [-0.031143, -0.007387] |
| Continued supervision · final supervision · final feedback | 0.663831 | -0.021001 [-0.030292, -0.011806] |
| Final supervision | 0.664074 | -0.021244 [-0.032934, -0.010119] |
| Sampled gradient · random start · mixed feedback | 0.685029 | -0.042199 [-0.056709, -0.027818] |
| Imitation · random start · final feedback | 0.689272 | -0.046442 [-0.059379, -0.033506] |
| PaFu-KV rescoring | 0.690340 | -0.047510 [-0.062464, -0.032596] |
| PaFu-KV write-once | 0.695516 | -0.052685 [-0.067508, -0.037591] |

Each lower or higher count requires the paired 95% interval to exclude zero. The 20,000 draws resample 32 independent families with siblings and fitted seeds together. Intervals are conditional on the three fits and unadjusted for searching across policies. Sorting by mean error does not establish a winning method. This table does not measure physical actions or independent replication.
