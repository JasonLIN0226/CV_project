# Sparse policy gradients on PushT

[Protocol](protocol.md) · [Objective and gradient](method.md) · [Implementation stress test](stress.md)

The world model is frozen. The selector receives the four recent observations, two retained observations, ages and causal action features. Its decision changes the memory evaluated at the current and every later query. The primary statistic is greedy mixed MSE, averaged over +6 and +12 and split equally between the final query and earlier mean. Lower is better.

| Start and paths | Scene | Sparse | Table, 16 paths | Exact DP | Sparse − table [95%] | Sparse − exact [95%] |
|---|---|---:|---:|---:|---:|---:|
| mixed16 | Clean | 0.63495 | 0.63650 | 0.63693 | -0.00155 [-0.00717, +0.00378] | -0.00198 [-0.00723, +0.00340] |
| mixed16 | Distractors | 0.66033 | 0.65487 | 0.65389 | +0.00546 [-0.00105, +0.01196] | +0.00644 [-0.00233, +0.01586] |

The four-path arms also change the sampling budget. Cold runs initialize the selector from random weights. Mixed runs inherit supervised weights trained from a dense table. The cold4 comparison uses a [local CPU run](local.md) with a different random number implementation. All archived comparators used H200. The matched exact checkpoints are `cold_mixed_DP` and `mixed_mixed_DP`. The older `cold_DP` uses terminal-only feedback and is excluded from this contrast. An interval crossing zero leaves the difference unresolved.

## Total work per fitted selector

Averages across the three paired fits. Forecasts count evaluated memory-dependent outputs after sharing exact duplicates within a minibatch. The dense implementation can reuse one table of 60,455,316 outputs. The recent backbone runs on 138,393 distinct clocks per sparse epoch and once per clock for the table. Its outputs are independent of the memory.

| Start and paths | Scene | Forecasts, 30 epochs | % of table once | Training s | H200 table + sampled s | Peak allocated MiB |
|---|---|---:|---:|---:|---:|---:|
| mixed16 | Clean | 14,591,822 | 24.1% | 83.5 | 92.7 | 1,780 |
| mixed16 | Distractors | 13,754,402 | 22.8% | 84.4 | 93.8 | 1,779 |

Counting forecasts alone cannot establish speedup. The dense implementation also shares token encodings and uses captured GPU graphs. Timings exclude input loading, world model pretraining, supervised startup and validation. Hardware and concurrent jobs differ. Peak memory is the PyTorch CUDA allocator high-water mark for training including resident inputs. Comparable dense peak memory was unavailable.

## Forecast components and individual fits

| Start and paths | Scene | World model / selector | Earlier | Final | Mixed | Oldest age | Newer age |
|---|---|---|---:|---:|---:|---:|---:|
| mixed16 | Clean | 17 / 113 | 0.816064 | 0.466661 | 0.641362 | 45.3 | 22.2 |
| mixed16 | Clean | 29 / 127 | 0.823273 | 0.476143 | 0.649708 | 45.0 | 21.9 |
| mixed16 | Clean | 43 / 149 | 0.774652 | 0.452896 | 0.613774 | 44.1 | 17.1 |
| mixed16 | Distractors | 17 / 113 | 0.830624 | 0.480087 | 0.655355 | 45.0 | 16.8 |
| mixed16 | Distractors | 29 / 127 | 0.827534 | 0.504671 | 0.666103 | 44.4 | 13.0 |
| mixed16 | Distractors | 43 / 149 | 0.831615 | 0.487473 | 0.659544 | 45.4 | 13.1 |

Ages count frames at the final query. The paired bootstrap averages three siblings and three matched fits within each of 32 development families, then resamples families 20,000 times with seed 65433. Intervals condition on the fitted seeds and have no multiplicity adjustment. Each run has 45–51 decisions per trajectory. The exercise tests forecast quality on the existing logged histories. It does not evaluate physical success, generalization to longer recorded episodes or the reserved confirmation split.
