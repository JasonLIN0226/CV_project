# Sparse policy gradients on PushT

[Protocol](protocol.md) · [Objective and gradient](method.md) · [Implementation stress test](stress.md)

The world model is frozen. The selector receives the four recent observations, two retained observations, ages and causal action features. Its decision changes the memory evaluated at the current and every later query. The primary statistic is greedy mixed MSE, averaged over +6 and +12 and split equally between the final query and earlier mean. Lower is better.

| Start and paths | Scene | Sparse | Table, 16 paths | Exact DP | Sparse − table [95%] | Sparse − exact [95%] |
|---|---|---:|---:|---:|---:|---:|
| cold4 | Clean | 0.67848 | 0.68503 | 0.69174 | -0.00655 [-0.01914, +0.00643] | -0.01327 [-0.02723, +0.00123] |
| cold4 | Distractors | 0.66582 | 0.66394 | 0.66513 | +0.00188 [-0.00449, +0.00856] | +0.00069 [-0.00479, +0.00620] |

The four-path arms also change the sampling budget. Cold runs initialize the selector from random weights. Mixed runs inherit supervised weights trained from a dense table. The cold4 comparison uses a [local CPU run](local.md) with a different random number implementation. All archived comparators used H200. The matched exact checkpoints are `cold_mixed_DP` and `mixed_mixed_DP`. The older `cold_DP` uses terminal-only feedback and is excluded from this contrast. An interval crossing zero leaves the difference unresolved.

## Total work per fitted selector

Averages across the three paired fits. Forecasts count evaluated memory-dependent outputs after sharing exact duplicates within a minibatch. The dense implementation can reuse one table of 60,455,316 outputs. The recent backbone runs on 138,393 distinct clocks per sparse epoch and once per clock for the table. Its outputs are independent of the memory.

| Start and paths | Scene | Forecasts, 30 epochs | % of table once | Training s | H200 table + sampled s | Peak allocated MiB |
|---|---|---:|---:|---:|---:|---:|
| cold4 | Clean | 5,700,844 | 9.4% | 1082.8 | 93.1 | — |
| cold4 | Distractors | 5,115,158 | 8.5% | 1093.1 | 92.6 | — |

Counting forecasts alone cannot establish speedup. The dense implementation also shares token encodings and uses captured GPU graphs. Timings exclude input loading, world model pretraining, supervised startup and validation. Hardware and concurrent jobs differ. Peak memory is the PyTorch CUDA allocator high-water mark for training including resident inputs. Comparable dense peak memory was unavailable.

## Forecast components and individual fits

| Start and paths | Scene | World model / selector | Earlier | Final | Mixed | Oldest age | Newer age |
|---|---|---|---:|---:|---:|---:|---:|
| cold4 | Clean | 17 / 113 | 0.848562 | 0.527809 | 0.688186 | 44.1 | 35.9 |
| cold4 | Clean | 29 / 127 | 0.853908 | 0.559974 | 0.706941 | 44.8 | 39.5 |
| cold4 | Clean | 43 / 149 | 0.850548 | 0.430055 | 0.640302 | 45.7 | 27.1 |
| cold4 | Distractors | 17 / 113 | 0.830577 | 0.520471 | 0.675524 | 45.9 | 40.3 |
| cold4 | Distractors | 29 / 127 | 0.829275 | 0.502510 | 0.665892 | 44.9 | 39.2 |
| cold4 | Distractors | 43 / 149 | 0.824920 | 0.487148 | 0.656034 | 45.1 | 38.2 |

Ages count frames at the final query. The paired bootstrap averages three siblings and three matched fits within each of 32 development families, then resamples families 20,000 times with seed 65433. Intervals condition on the fitted seeds and have no multiplicity adjustment. Each run has 45–51 decisions per trajectory. The exercise tests forecast quality on the existing logged histories. It does not evaluate physical success, generalization to longer recorded episodes or the reserved confirmation split.
