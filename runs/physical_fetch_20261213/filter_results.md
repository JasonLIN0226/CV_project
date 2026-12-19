# Two bytes of belief state on FetchSlide

**On the three-material surface, a two-byte response estimate reached 85.02% success.** The causal two-trial reference reached 86.81%. Its advantage was 1.78 percentage points [0.49, 2.99]. The same launch menu could achieve at most 94.72% if the controller knew every outcome in advance. That leaves **9.70 points [8.31, 11.11]** above this filter, below the ten-point E3 criterion on the measured sample. The interval includes ten points. Independent families could change this estimate.

These are controlled [FetchSlide-v4 variants](protocol.md) on [two surfaces](patches.md). Each development set has 48 independent families with six profiles and five goal distances per family. The controller gets eight calibration trials in a random order. Only the commanded launch ID and measured displacement bin are available as one byte after each trial. The goal is hidden until all observations have been processed. Each decision selects a single launch from the same 16 actions.

| Success | Constant surface | Three materials |
|---|---:|---:|
| Recent fixture only | 30.21% | 40.63% |
| Full eight-trial empirical model | 93.61% | 88.47% |
| Strongest prior fixed rule | 92.64% | 78.19% |
| Quantized GRU | 91.97% | 80.19% |
| Response support filter | 88.47% | 72.78% |
| Six-prototype filter | 92.22% | 73.19% |
| Projected empirical belief | **93.17%** | **85.02%** |
| Two-trial causal reference | 92.92% | 86.81% |
| Privileged best factual launch | 96.39% | 94.72% |

The strongest prior fixed rule here is the highest-scoring [archived fixed or streaming rule](controls.md) before the GRU and new filters. It chose the fastest two probes on constant friction and two probes near the designated medium and fast speeds on the heterogeneous surface. The three new filters are system-identification controls. They have their own prediction functions. These scores cannot establish superiority of one learned selector over another.

## Why projection matters

The [first controls](filter.md) represent uncertainty in two ways. The support filter discards training profiles inconsistent with the closest observed travel bin. Its finite dictionary left 144 of 2,304 updates unchanged on the constant surface and 168 on the three-material surface because the new support lacked an entry. The prototype model represents profiles with six clusters, then stores their approximate posterior probabilities as a single integer.

The [additional filter](filter_belief.md) keeps uncertainty across all 576 training response profiles. It uses the same squared-bin likelihood as the existing empirical model. After each trial it projects the posterior onto one of 16,384 precomputed distributions, using Hellinger distance. The resulting index takes two bytes. This preserves several possible responses to future launches. On the three-material surface it gained 11.83 points [9.56, 14.10] over the prototype filter and 4.84 [2.78, 6.92] over the GRU. The methods also differ in their shared model sizes and computation.

| Projected belief minus comparison, points [95%] | Constant | Three materials |
|---|---:|---:|
| Recent fixture only | +62.96 [61.67, 64.21] | +44.40 [40.58, 48.13] |
| Strongest prior fixed rule | +0.53 [−0.67, 1.81] | +6.83 [4.14, 9.81] |
| Quantized GRU | +1.20 [0.46, 1.99] | +4.84 [2.78, 6.92] |
| Causal reference | +0.25 [−0.51, 1.06] | −1.78 [−2.99, −0.49] |
| Full history | −0.44 [−1.02, 0.14] | −3.45 [−4.77, −2.20] |

## Cost, checks and limits

Each projected filter used 57,286,656 bytes of shared model arrays in addition to its two-byte episode state. Each write required a nearest-distribution search, with the full table of candidate actions decoded once at the end. Fitting the dictionary took 98–104 ms. Processing all 288 development histories and choosing all goal-dependent actions in batches took 460–500 ms per fitted filter on the local CPU. These are measurements with shared training tables already loaded. The support filter's reported storage is a packed representation estimate and excludes Python container overhead.

Codebook seeds 17, 29 and 43 gave success rates of 93.125%, 93.125% and 93.264% on constant friction and 84.861%, 85.486% and 84.722% on three materials. We averaged rates across seeds. Each deployed instance uses one codebook. Paired intervals use 20,000 resamples of whole families with seed 191223 and all siblings, goals and fitted models grouped. The same development records motivated the additional filter. The intervals condition on the fits and have no adjustment for multiple comparisons. No confirmation data were used.

All ten synthetic checks passed. A separate replay of individual projections recovered every final state and all 8,640 decisions of the six projected filters. Direct exponential weighting of the final codewords agreed with every action. A second pass reproduced all 124 interval records across the four reports, including repeated controls. The support and prototype checks recovered the decisions from stored states, and the support filter was also replayed with direct row masks.

[Support and prototype code](../../scripts/aggregate_results/physical_fetch_filter.py) · [Synthetic tests](../../tests/pusht/test_physical_fetch_filter.py) · [Constant results](filter_constant.json) · [Three-material results](filter_patches.json)

[Projected filter code](../../scripts/aggregate_results/physical_fetch_filter_belief.py) · [Synthetic tests](../../tests/pusht/test_physical_fetch_filter_belief.py) · [Constant results](filter_belief_constant.json) · [Three-material results](filter_belief_patches.json)
