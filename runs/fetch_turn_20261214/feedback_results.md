# What happens when the recurrent baseline can correct its push?

**At eight stations the calibrated recurrent controller succeeds on 61.81% of requests. Even an ideal controller restricted to addressing two stations has at most 4.52 percentage points left on this development bank.** The three-station bound leaves 7.30 points. Both miss the ten-point E3 criterion. This resolves the eight-station question left open in the [original bound](exact.md).

[Design](feedback.md) · [All fitted seeds and commands](feedback.json) · [Executed check](live.json) · [Implementation](../../scripts/aggregate_results/fetch_turn_feedback.py)

## Where the improvement came from

Every row uses the same three bytes throughout the stream. Each of eight packages gets three bits after each of its eight observations. This test uses the angle sensor. The delivery station, face and desired angle arrive only after storage. The shared training table and model parameters are fixed across episodes. The decision head can use the public initial offset. After the first stroke it can measure planar displacement and rotation to 0.5 mm and 1° precision.

| Controller on eight stations | Success | Change from previous row in points |
|---|---:|---:|
| Original GRU head commits to both strokes | 54.62% | — |
| Estimate success from training cases with similar code and geometry, commit to both strokes | 59.01% | +4.39 |
| Same first stroke, choose the continuation after six ticks | 61.45% | +2.44 [2.06, 2.84] |
| Choose the first stroke by estimated chance of a feasible continuation, then use feedback | 61.81% | +0.35 [0.08, 0.63] |

The total gain is **7.19 points [6.56, 7.88]**. Only the second-to-third row contrast isolates the value of feedback with both the calibration estimator and first stroke held fixed. The last row uses the observed availability of successful continuations on training examples to choose a prefix. Its deployed continuation can still miss. A separate check using the original GRU's first stroke and the new suffix rule scored 58.43%, up 3.82 points [3.48, 4.17] over the original. The new head requires access to a fixed training bank for inference. It changes the inference cost, while per-episode memory stays fixed.

## How much room is left?

The ideal controller chooses its served stations before the request. A served station gets perfect state information. Every station without a record can use the fact of omission and receives perfect physical information after the first stroke. These are upper bounds on a class of controllers. The packed GRU has a code for every station.

| Stations | Measured corrected GRU | Two-station bound | Maximum gain [95%] | Three-station bound | Maximum gain [95%] |
|---:|---:|---:|---:|---:|---:|
| 2 | 66.34% | 73.09% | 6.75 [6.13, 7.39] | 73.09% | 6.75 [6.13, 7.39] |
| 4 | 65.14% | 70.44% | 5.31 [4.60, 6.03] | 72.54% | 7.41 [6.74, 8.08] |
| 8 | 61.81% | 66.33% | 4.52 [3.61, 5.43] | 69.11% | 7.30 [6.47, 8.15] |

The bound assumes station-local retrieval. A missing station cannot access other records or metadata to decode a message. It does not apply to arbitrary 24-bit summaries. The perfect-state limit for any memory is 73.09%, 11.28 points above the eight-station corrected GRU. Score differences use unrounded rates. All intervals use 20,000 paired resamples of the same 48 development fixtures after averaging all outcomes and the three fixed fits. The interleaved histories combine independent settings at a shared fixture, without contact between stations.

## Replay

Suppressing the recurrent code reproduced the original recent-only and reactive choices exactly. Each policy’s requested station depends only on its own settings, so averaging over all 18 settings and ten requests is exact under the specified product distribution. The [live check](../../scripts/aggregate_results/fetch_turn_live.py) assembled 64 successive writes into an actual three-byte array for each fixture and ran 192 MuJoCo deliveries for seed 17 across both faces and both corrected policies. The controller chose the continuation from the measured motion of the selected first stroke. All command indices and every pose in the 20-tick traces matched the simulation bank exactly. These checks reuse existing fixtures and do not add independent observations.
