# Does the training order matter more when the display moves to reset?

This is a secondary analysis added after reading the [nine-pair results](results.md). The primary mixed-error comparison with distractors on the original episodes remains inconclusive. The earlier display is a separate stress test.

Δ equals the error with increasing delays minus the control error. The last column subtracts the original Δ from the reset-display Δ within each episode and fitted seed pair. Negative change means a larger relative benefit of increasing delay on the stress test. Shuffled training uses exactly the same examples as increasing training. Native training never uses the shorter-delay edits.

| Rendering | Training | Control | Original Δ | Reset Δ | Paired change [95%] |
|---|---|---|---:|---:|---:|
| Clean | mixed | shuffled | -0.012040 | -0.011850 | +0.000191 [-0.005896, +0.005955] |
| Clean | mixed | native | -0.043056 | -0.037199 | +0.005857 [-0.001497, +0.013425] |
| Clean | terminal | shuffled | +0.001908 | +0.000330 | -0.001578 [-0.008017, +0.003947] |
| Clean | terminal | native | -0.087253 | -0.091721 | -0.004468 [-0.021075, +0.011756] |
| Distractors | mixed | shuffled | -0.004005 | -0.009343 | -0.005338 [-0.010125, -0.000094] |
| Distractors | mixed | native | -0.003506 | -0.010645 | -0.007139 [-0.011844, -0.002326] |
| Distractors | terminal | shuffled | -0.005239 | -0.009833 | -0.004594 [-0.013416, +0.004478] |
| Distractors | terminal | native | -0.006374 | -0.014351 | -0.007977 [-0.016539, +0.000455] |

## Components after mixed training

| Rendering | Control | Final MSE change | Earlier MSE change | Change in hit rate, fraction |
|---|---|---:|---:|---:|
| Clean | shuffled | -0.005068 [-0.013079, +0.002497] | +0.005449 [-0.001398, +0.012406] | +0.010417 [-0.002315, +0.023148] |
| Clean | native | -0.001536 [-0.013005, +0.009942] | +0.013251 [+0.004745, +0.022050] | +0.020833 [-0.015046, +0.059028] |
| Distractors | shuffled | -0.009471 [-0.018747, +0.000638] | -0.001205 [-0.004392, +0.001894] | +0.017361 [-0.015046, +0.049769] |
| Distractors | native | -0.014404 [-0.024450, -0.004243] | +0.000126 [-0.003534, +0.003217] | +0.025463 [-0.002315, +0.060185] |

Moving the three-frame display to reset increases the time to the final prediction. It also places two frames in memory before the first eviction and changes which observations earlier queries predict. The change cannot isolate delay alone. A hit means either retained frame belongs to the display. Positive hit changes favor increasing training.

These are 32 reused development families, each averaged over three siblings and nine fixed seed combinations. The same 20,000 paired family draws give unadjusted percentile intervals. [By-family and per-seed effects](interactions.json) · [Code](../../scripts/aggregate_results/acquisition_delay_interactions.py)
