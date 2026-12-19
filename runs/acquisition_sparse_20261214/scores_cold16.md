# Sparse policy gradients on PushT

[Protocol](protocol.md) · [Objective and gradient](method.md) · [Implementation stress test](stress.md)

The world model is frozen. The selector receives the four recent observations, two retained observations, ages and causal action features. Its decision changes the memory evaluated at the current and every later query. The primary statistic is greedy mixed MSE, averaged over +6 and +12 and split equally between the final query and earlier mean. Lower is better.

| Start and paths | Scene | Sparse | Table, 16 paths | Exact DP | Sparse − table [95%] | Sparse − exact [95%] |
|---|---|---:|---:|---:|---:|---:|
| cold16 | Clean | 0.68194 | 0.68503 | 0.69174 | -0.00309 [-0.01430, +0.00720] | -0.00980 [-0.02074, +0.00084] |
| cold16 | Distractors | 0.66329 | 0.66394 | 0.66513 | -0.00065 [-0.00787, +0.00655] | -0.00184 [-0.00891, +0.00475] |

The four-path arms also change the sampling budget. Cold runs initialize the selector from random weights. Mixed runs inherit supervised weights trained from a dense table. The cold4 comparison uses a [local CPU run](local.md) with a different random number implementation. All archived comparators used H200. The matched exact checkpoints are `cold_mixed_DP` and `mixed_mixed_DP`. The older `cold_DP` uses terminal-only feedback and is excluded from this contrast. An interval crossing zero leaves the difference unresolved.

## Total work per fitted selector

Averages across the three paired fits. Forecasts count evaluated memory-dependent outputs after sharing exact duplicates within a minibatch. The dense implementation can reuse one table of 60,455,316 outputs. The recent backbone runs on 138,393 distinct clocks per sparse epoch and once per clock for the table. Its outputs are independent of the memory.

| Start and paths | Scene | Forecasts, 30 epochs | % of table once | Training s | H200 table + sampled s | Peak allocated MiB |
|---|---|---:|---:|---:|---:|---:|
| cold16 | Clean | 6,222,830 | 10.3% | 80.7 | 93.1 | 1,776 |
| cold16 | Distractors | 6,109,308 | 10.1% | 80.3 | 92.6 | 1,777 |

Counting forecasts alone cannot establish speedup. The dense implementation also shares token encodings and uses captured GPU graphs. Timings exclude input loading, world model pretraining, supervised startup and validation. Hardware and concurrent jobs differ. Peak memory is the PyTorch CUDA allocator high-water mark for training including resident inputs. Comparable dense peak memory was unavailable.

## Forecast components and individual fits

| Start and paths | Scene | World model / selector | Earlier | Final | Mixed | Oldest age | Newer age |
|---|---|---|---:|---:|---:|---:|---:|
| cold16 | Clean | 17 / 113 | 0.832617 | 0.542268 | 0.687443 | 45.4 | 40.1 |
| cold16 | Clean | 29 / 127 | 0.846737 | 0.550730 | 0.698733 | 42.8 | 33.9 |
| cold16 | Clean | 43 / 149 | 0.800726 | 0.518572 | 0.659649 | 44.4 | 40.6 |
| cold16 | Distractors | 17 / 113 | 0.831992 | 0.510822 | 0.671407 | 44.9 | 36.0 |
| cold16 | Distractors | 29 / 127 | 0.824649 | 0.494368 | 0.659508 | 45.6 | 40.4 |
| cold16 | Distractors | 43 / 149 | 0.825606 | 0.492283 | 0.658944 | 45.8 | 44.1 |

Ages count frames at the final query. The paired bootstrap averages three siblings and three matched fits within each of 32 development families, then resamples families 20,000 times with seed 65433. Intervals condition on the fitted seeds and have no multiplicity adjustment. Each run has 45–51 decisions per trajectory. The exercise tests forecast quality on the existing logged histories. It does not evaluate physical success, generalization to longer recorded episodes or the reserved confirmation split.
