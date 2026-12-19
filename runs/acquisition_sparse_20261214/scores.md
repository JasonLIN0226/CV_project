# Sparse policy gradients on PushT

[Protocol](protocol.md) · [Objective and gradient](method.md) · [Implementation stress test](stress.md)

The world model is frozen. The selector receives the four recent observations, two retained observations, ages and causal action features. Its decision changes the memory evaluated at the current and every later query. The primary statistic is greedy mixed MSE, averaged over +6 and +12 and split equally between the final query and earlier mean. Lower is better.

| Start and paths | Scene | Sparse | Table, 16 paths | Exact DP | Sparse − table [95%] | Sparse − exact [95%] |
|---|---|---:|---:|---:|---:|---:|
| mixed16 | Clean | 0.63495 | 0.63650 | 0.63693 | -0.00155 [-0.00717, +0.00378] | -0.00198 [-0.00723, +0.00340] |
| mixed16 | Distractors | 0.66033 | 0.65487 | 0.65389 | +0.00546 [-0.00105, +0.01196] | +0.00644 [-0.00233, +0.01586] |
| cold16 | Clean | 0.68194 | 0.68503 | 0.69174 | -0.00309 [-0.01430, +0.00720] | -0.00980 [-0.02074, +0.00084] |
| cold16 | Distractors | 0.66329 | 0.66394 | 0.66513 | -0.00065 [-0.00787, +0.00655] | -0.00184 [-0.00891, +0.00475] |
| mixed4 | Clean | 0.63773 | 0.63650 | 0.63693 | +0.00122 [-0.00396, +0.00582] | +0.00080 [-0.00614, +0.00739] |
| mixed4 | Distractors | 0.65343 | 0.65487 | 0.65389 | -0.00144 [-0.00721, +0.00412] | -0.00046 [-0.00829, +0.00775] |
| cold4 | Clean | 0.67848 | 0.68503 | 0.69174 | -0.00655 [-0.01914, +0.00643] | -0.01327 [-0.02723, +0.00123] |
| cold4 | Distractors | 0.66582 | 0.66394 | 0.66513 | +0.00188 [-0.00449, +0.00856] | +0.00069 [-0.00479, +0.00620] |

The four-path arms also change the sampling budget. Cold runs initialize the selector from random weights. Mixed runs inherit supervised weights trained from a dense table. The cold4 comparison uses a [local CPU run](local.md) with a different random number implementation. All archived comparators used H200. The matched exact checkpoints are `cold_mixed_DP` and `mixed_mixed_DP`. The older `cold_DP` uses terminal-only feedback and is excluded from this contrast. An interval crossing zero leaves the difference unresolved.

## Total work per fitted selector

Averages across the three paired fits. Forecasts count evaluated memory-dependent outputs after sharing exact duplicates within a minibatch. The dense implementation can reuse one table of 60,455,316 outputs. The recent backbone runs on 138,393 distinct clocks per sparse epoch and once per clock for the table. Its outputs are independent of the memory.

| Start and paths | Scene | Forecasts, 30 epochs | % of table once | Training s | H200 table + sampled s | Peak allocated MiB |
|---|---|---:|---:|---:|---:|---:|
| mixed16 | Clean | 14,591,822 | 24.1% | 83.5 | 92.7 | 1,780 |
| mixed16 | Distractors | 13,754,402 | 22.8% | 84.4 | 93.8 | 1,779 |
| cold16 | Clean | 6,222,830 | 10.3% | 80.7 | 93.1 | 1,776 |
| cold16 | Distractors | 6,109,308 | 10.1% | 80.3 | 92.6 | 1,777 |
| mixed4 | Clean | 9,306,209 | 15.4% | 81.3 | 92.7 | 775 |
| mixed4 | Distractors | 9,267,883 | 15.3% | 82.6 | 93.8 | 775 |
| cold4 | Clean | 5,700,844 | 9.4% | 1082.8 | 93.1 | — |
| cold4 | Distractors | 5,115,158 | 8.5% | 1093.1 | 92.6 | — |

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
| cold16 | Clean | 17 / 113 | 0.832617 | 0.542268 | 0.687443 | 45.4 | 40.1 |
| cold16 | Clean | 29 / 127 | 0.846737 | 0.550730 | 0.698733 | 42.8 | 33.9 |
| cold16 | Clean | 43 / 149 | 0.800726 | 0.518572 | 0.659649 | 44.4 | 40.6 |
| cold16 | Distractors | 17 / 113 | 0.831992 | 0.510822 | 0.671407 | 44.9 | 36.0 |
| cold16 | Distractors | 29 / 127 | 0.824649 | 0.494368 | 0.659508 | 45.6 | 40.4 |
| cold16 | Distractors | 43 / 149 | 0.825606 | 0.492283 | 0.658944 | 45.8 | 44.1 |
| mixed4 | Clean | 17 / 113 | 0.817585 | 0.459979 | 0.638782 | 45.5 | 22.9 |
| mixed4 | Clean | 29 / 127 | 0.823858 | 0.483115 | 0.653487 | 43.1 | 19.3 |
| mixed4 | Clean | 43 / 149 | 0.777901 | 0.463926 | 0.620913 | 45.2 | 19.5 |
| mixed4 | Distractors | 17 / 113 | 0.836874 | 0.468708 | 0.652791 | 45.4 | 20.4 |
| mixed4 | Distractors | 29 / 127 | 0.826873 | 0.489300 | 0.658087 | 44.5 | 13.6 |
| mixed4 | Distractors | 43 / 149 | 0.835970 | 0.462870 | 0.649420 | 45.3 | 13.7 |
| cold4 | Clean | 17 / 113 | 0.848562 | 0.527809 | 0.688186 | 44.1 | 35.9 |
| cold4 | Clean | 29 / 127 | 0.853908 | 0.559974 | 0.706941 | 44.8 | 39.5 |
| cold4 | Clean | 43 / 149 | 0.850548 | 0.430055 | 0.640302 | 45.7 | 27.1 |
| cold4 | Distractors | 17 / 113 | 0.830577 | 0.520471 | 0.675524 | 45.9 | 40.3 |
| cold4 | Distractors | 29 / 127 | 0.829275 | 0.502510 | 0.665892 | 44.9 | 39.2 |
| cold4 | Distractors | 43 / 149 | 0.824920 | 0.487148 | 0.656034 | 45.1 | 38.2 |

Ages count frames at the final query. The paired bootstrap averages three siblings and three matched fits within each of 32 development families, then resamples families 20,000 times with seed 65433. Intervals condition on the fitted seeds and have no multiplicity adjustment. Each run has 45–51 decisions per trajectory. The exercise tests forecast quality on the existing logged histories. It does not evaluate physical success, generalization to longer recorded episodes or the reserved confirmation split.
