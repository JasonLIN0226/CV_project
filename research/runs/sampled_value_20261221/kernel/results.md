# Sampled values on modified FetchSlide

Exploratory replay on 64 previously inspected physical setups with 128 inventories each. We verified the greedy commands against the frozen planner and their outcomes against the simulator archive. No new physical outcomes were collected for this comparison.

Each rate averages inventories and available fixed fits within a setup. We resample the 64 setups jointly 20,000 times with seed 190920. Intervals are pointwise and conditional on the fits. They exclude uncertainty from model selection and multiple comparisons.

## What survives in two slots?

All rates are over every inventory, in percent. A viable pair would succeed if both retained pucks were loaded. Missing either role counts as a nonviable pair. The planner can choose any of the 64 loads, so actual success can differ from pair viability.

| Method | Both roles | Viable pair | Loaded retained pair | Tied maximum | Success [95% CI] |
|---|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 97.53 | 43.60 | 73.99 | 26.01 | 45.26 [42.28, 48.18] |
| kernel | 93.31 | 71.53 | 86.13 | 13.87 | 72.68 [70.23, 74.94] |
| Fitted future regret | 97.88 | 72.90 | 89.38 | 10.62 | 73.73 [71.52, 75.84] |
| Fitted fixed survivors | 76.05 | 47.36 | 74.33 | 25.67 | 50.34 [48.34, 52.39] |
| Neural imitation, supervised start | 94.46 | 59.03 | 73.86 | 26.14 | 61.50 [59.40, 63.46] |
| Neural imitation, random start | 99.10 | 44.30 | 63.90 | 36.10 | 47.92 [45.65, 50.06] |

## Paired success comparisons

Differences subtract the comparator from the named policy in percentage points. All methods use the same evaluation inventories. Training data access, representation, compute and initialization can differ. Fitted tables enumerate feasible pairs. The peak and coverage rules use task knowledge. Full history exceeds the two-slot budget.

### kernel

| Comparator | Success (%) | Difference [95% CI] | Result |
|---|---:|---:|---|
| Tuned sampled policy gradient | 45.26 | +27.42 [+24.96, +29.81] | better |
| Fitted future regret | 73.73 | -1.05 [-2.25, +0.15] | inconclusive |
| Fitted fixed survivors | 50.34 | +22.34 [+19.49, +25.07] | better |
| Fitted KL regret | 72.94 | -0.26 [-1.37, +0.83] | inconclusive |
| Neural imitation, supervised start | 61.50 | +11.18 [+9.36, +12.91] | better |
| Exact regret, supervised start | 58.86 | +13.82 [+11.80, +15.71] | better |
| Exact regret, random start | 48.28 | +24.40 [+22.00, +26.74] | better |
| Neural imitation, random start | 47.92 | +24.76 [+22.10, +27.29] | better |
| Supervised initialization | 38.60 | +34.08 [+32.11, +35.97] | better |
| Cached sampled regret, supervised start, K=4 | 56.37 | +16.31 [+14.34, +18.17] | better |
| Cached sampled regret, supervised start, K=40 | 58.11 | +14.57 [+12.43, +16.59] | better |
| Cached sampled regret, random start, K=4 | 48.31 | +24.37 [+22.12, +26.60] | better |
| Cached sampled regret, random start, K=40 | 48.24 | +24.44 [+22.09, +26.73] | better |
| Two-byte GRU | 10.88 | +61.80 [+59.27, +64.09] | better |
| Coverage rule | 72.11 | +0.57 [-2.53, +3.62] | inconclusive |
| Peak rule | 76.12 | -3.44 [-5.44, -1.44] | worse |
| Arrival model | 75.32 | -2.64 [-3.68, -1.60] | worse |
| FIFO | 11.10 | +61.58 [+59.17, +63.81] | better |
| Reservoir | 13.75 | +58.94 [+56.52, +61.22] | better |
| Recent only | 7.84 | +64.84 [+62.31, +67.20] | better |
| Full history | 92.79 | -20.10 [-22.05, -18.09] | worse |

## Training work and individual fits

Counts are per fit. Elapsed training time excludes queue time. The tuned policy's original logs did not record peak resident memory.

| Method | Seed | Success (%) | Parameters | Decisions | Requests | Forecasts | Seconds | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 17 | 45.90 | 52,481 | 15,482,880 | 1,105,920 | 117,524 | 127.8 | — |
| Tuned sampled policy gradient | 29 | 45.36 | 52,481 | 15,482,880 | 1,105,920 | 117,257 | 124.7 | — |
| Tuned sampled policy gradient | 43 | 44.52 | 52,481 | 15,482,880 | 1,105,920 | 128,035 | 220.9 | — |
| kernel | 17 | 72.61 | 16,849 | 1,548,288 | 110,592 | 81,090 | 39.7 | 943.9 |
| kernel | 29 | 73.05 | 16,849 | 1,548,288 | 110,592 | 81,845 | 39.2 | 949.4 |
| kernel | 43 | 72.39 | 16,849 | 1,548,288 | 110,592 | 80,672 | 39.3 | 945.4 |
