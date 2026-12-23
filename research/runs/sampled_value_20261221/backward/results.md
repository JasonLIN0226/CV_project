# Sampled values on modified FetchSlide

Exploratory replay on 64 previously inspected physical setups with 128 inventories each. We verified the greedy commands against the frozen planner and their outcomes against the simulator archive. No new physical outcomes were collected for this comparison.

Each rate averages inventories and available fixed fits within a setup. We resample the 64 setups jointly 20,000 times with seed 190920. Intervals are pointwise and conditional on the fits. They exclude uncertainty from model selection and multiple comparisons.

## What survives in two slots?

All rates are over every inventory, in percent. A viable pair would succeed if both retained pucks were loaded. Missing either role counts as a nonviable pair. The planner can choose any of the 64 loads, so actual success can differ from pair viability.

| Method | Both roles | Viable pair | Loaded retained pair | Tied maximum | Success [95% CI] |
|---|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 97.53 | 43.60 | 73.99 | 26.01 | 45.26 [42.28, 48.18] |
| backward | 91.15 | 66.92 | 82.80 | 17.20 | 68.28 [66.11, 70.34] |
| Fitted future regret | 97.88 | 72.90 | 89.38 | 10.62 | 73.73 [71.52, 75.84] |
| Fitted fixed survivors | 76.05 | 47.36 | 74.33 | 25.67 | 50.34 [48.34, 52.39] |
| Neural imitation, supervised start | 94.46 | 59.03 | 73.86 | 26.14 | 61.50 [59.40, 63.46] |
| Neural imitation, random start | 99.10 | 44.30 | 63.90 | 36.10 | 47.92 [45.65, 50.06] |

## Paired success comparisons

Differences subtract the comparator from the named policy in percentage points. All methods use the same evaluation inventories. Training data access, representation, compute and initialization can differ. Fitted tables enumerate feasible pairs. The peak and coverage rules use task knowledge. Full history exceeds the two-slot budget.

### backward

| Comparator | Success (%) | Difference [95% CI] | Result |
|---|---:|---:|---|
| Tuned sampled policy gradient | 45.26 | +23.02 [+20.94, +25.01] | better |
| Fitted future regret | 73.73 | -5.45 [-6.68, -4.21] | worse |
| Fitted fixed survivors | 50.34 | +17.94 [+15.32, +20.50] | better |
| Fitted KL regret | 72.94 | -4.66 [-5.69, -3.59] | worse |
| Neural imitation, supervised start | 61.50 | +6.78 [+5.51, +8.02] | better |
| Exact regret, supervised start | 58.86 | +9.42 [+8.02, +10.79] | better |
| Exact regret, random start | 48.28 | +20.00 [+18.18, +21.79] | better |
| Neural imitation, random start | 47.92 | +20.36 [+18.21, +22.51] | better |
| Supervised initialization | 38.60 | +29.68 [+28.04, +31.27] | better |
| Cached sampled regret, supervised start, K=4 | 56.37 | +11.91 [+10.49, +13.31] | better |
| Cached sampled regret, supervised start, K=40 | 58.11 | +10.17 [+8.56, +11.76] | better |
| Cached sampled regret, random start, K=4 | 48.31 | +19.97 [+18.28, +21.69] | better |
| Cached sampled regret, random start, K=40 | 48.24 | +20.04 [+18.27, +21.81] | better |
| Two-byte GRU | 10.88 | +57.40 [+55.19, +59.53] | better |
| Coverage rule | 72.11 | -3.83 [-6.85, -0.79] | worse |
| Peak rule | 76.12 | -7.85 [-9.59, -6.12] | worse |
| Arrival model | 75.32 | -7.04 [-8.19, -5.85] | worse |
| FIFO | 11.10 | +57.18 [+55.05, +59.20] | better |
| Reservoir | 13.75 | +54.53 [+52.37, +56.66] | better |
| Recent only | 7.84 | +60.44 [+58.16, +62.61] | better |
| Full history | 92.79 | -24.51 [-26.32, -22.61] | worse |

## Training work and individual fits

Counts are per fit. Elapsed training time excludes queue time. The tuned policy's original logs did not record peak resident memory.

| Method | Seed | Success (%) | Parameters | Decisions | Requests | Forecasts | Seconds | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 17 | 45.90 | 52,481 | 15,482,880 | 1,105,920 | 117,524 | 127.8 | — |
| Tuned sampled policy gradient | 29 | 45.36 | 52,481 | 15,482,880 | 1,105,920 | 117,257 | 124.7 | — |
| Tuned sampled policy gradient | 43 | 44.52 | 52,481 | 15,482,880 | 1,105,920 | 128,035 | 220.9 | — |
| backward | 17 | 71.15 | 9,360 | 1,548,288 | 110,592 | 82,816 | 47.7 | 1255.0 |
| backward | 29 | 67.93 | 9,360 | 1,548,288 | 110,592 | 83,039 | 45.6 | 1209.6 |
| backward | 43 | 65.75 | 9,360 | 1,548,288 | 110,592 | 82,350 | 45.2 | 1253.9 |
