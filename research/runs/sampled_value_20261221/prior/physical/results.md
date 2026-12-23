# Sampled values on modified FetchSlide

Exploratory replay on 64 previously inspected physical setups with 128 inventories each. We verified the greedy commands against the frozen planner and their outcomes against the simulator archive. No new physical outcomes were collected for this comparison.

Each rate averages inventories and available fixed fits within a setup. We resample the 64 setups jointly 20,000 times with seed 190920. Intervals are pointwise and conditional on the fits. They exclude uncertainty from model selection and multiple comparisons.

## What survives in two slots?

All rates are over every inventory, in percent. A viable pair would succeed if both retained pucks were loaded. Missing either role counts as a nonviable pair. The planner can choose any of the 64 loads, so actual success can differ from pair viability.

| Method | Both roles | Viable pair | Loaded retained pair | Tied maximum | Success [95% CI] |
|---|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 97.53 | 43.60 | 73.99 | 26.01 | 45.26 [42.28, 48.18] |
| kernel | 93.91 | 64.23 | 82.78 | 17.22 | 65.56 [63.02, 68.01] |
| Fitted future regret | 97.88 | 72.90 | 89.38 | 10.62 | 73.73 [71.52, 75.84] |
| Fitted fixed survivors | 76.05 | 47.36 | 74.33 | 25.67 | 50.34 [48.34, 52.39] |
| Neural imitation, supervised start | 94.46 | 59.03 | 73.86 | 26.14 | 61.50 [59.40, 63.46] |
| Neural imitation, random start | 99.10 | 44.30 | 63.90 | 36.10 | 47.92 [45.65, 50.06] |

## Paired success comparisons

Differences subtract the comparator from the named policy in percentage points. All methods use the same evaluation inventories. Training data access, representation, compute and initialization can differ. Fitted tables enumerate feasible pairs. The peak and coverage rules use task knowledge. Full history exceeds the two-slot budget.

### kernel

| Comparator | Success (%) | Difference [95% CI] | Result |
|---|---:|---:|---|
| Tuned sampled policy gradient | 45.26 | +20.30 [+18.40, +22.12] | better |
| Fitted future regret | 73.73 | -8.17 [-9.96, -6.37] | worse |
| Fitted fixed survivors | 50.34 | +15.22 [+12.27, +18.13] | better |
| Fitted KL regret | 72.94 | -7.37 [-8.93, -5.79] | worse |
| Neural imitation, supervised start | 61.50 | +4.06 [+2.48, +5.63] | better |
| Exact regret, supervised start | 58.86 | +6.70 [+5.25, +8.09] | better |
| Exact regret, random start | 48.28 | +17.28 [+15.56, +18.97] | better |
| Neural imitation, random start | 47.92 | +17.65 [+15.63, +19.63] | better |
| Supervised initialization | 38.60 | +26.96 [+24.89, +28.96] | better |
| Cached sampled regret, supervised start, K=4 | 56.37 | +9.20 [+7.72, +10.62] | better |
| Cached sampled regret, supervised start, K=40 | 58.11 | +7.45 [+5.71, +9.18] | better |
| Cached sampled regret, random start, K=4 | 48.31 | +17.26 [+15.67, +18.82] | better |
| Cached sampled regret, random start, K=40 | 48.24 | +17.32 [+15.64, +18.96] | better |
| Two-byte GRU | 10.88 | +54.68 [+52.12, +57.19] | better |
| Coverage rule | 72.11 | -6.54 [-9.82, -3.26] | worse |
| Peak rule | 76.12 | -10.56 [-12.83, -8.35] | worse |
| Arrival model | 75.32 | -9.75 [-11.38, -8.09] | worse |
| FIFO | 11.10 | +54.47 [+51.97, +56.85] | better |
| Reservoir | 13.75 | +51.82 [+49.26, +54.34] | better |
| Recent only | 7.84 | +57.73 [+55.07, +60.26] | better |
| Full history | 92.79 | -27.22 [-29.47, -24.95] | worse |

## Training work and individual fits

Counts are per fit. Elapsed training time excludes queue time. The tuned policy's original logs did not record peak resident memory.

| Method | Seed | Success (%) | Parameters | Decisions | Requests | Forecasts | Seconds | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 17 | 45.90 | 52,481 | 15,482,880 | 1,105,920 | 117,524 | 127.8 | — |
| Tuned sampled policy gradient | 29 | 45.36 | 52,481 | 15,482,880 | 1,105,920 | 117,257 | 124.7 | — |
| Tuned sampled policy gradient | 43 | 44.52 | 52,481 | 15,482,880 | 1,105,920 | 128,035 | 220.9 | — |
| kernel | 17 | 65.95 | 69,331 | 1,548,288 | 110,592 | 76,293 | 25.8 | 953.4 |
| kernel | 29 | 66.20 | 69,331 | 1,548,288 | 110,592 | 75,789 | 25.8 | 950.1 |
| kernel | 43 | 64.54 | 69,331 | 1,548,288 | 110,592 | 75,807 | 58.1 | 949.7 |
