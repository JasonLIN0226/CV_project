# Sampled values on modified FetchSlide

Exploratory replay on 64 previously inspected physical setups with 128 inventories each. We verified the greedy commands against the frozen planner and their outcomes against the simulator archive. No new physical outcomes were collected for this comparison.

Each rate averages inventories and available fixed fits within a setup. We resample the 64 setups jointly 20,000 times with seed 190920. Intervals are pointwise and conditional on the fits. They exclude uncertainty from model selection and multiple comparisons.

## What survives in two slots?

All rates are over every inventory, in percent. A viable pair would succeed if both retained pucks were loaded. Missing either role counts as a nonviable pair. The planner can choose any of the 64 loads, so actual success can differ from pair viability.

| Method | Both roles | Viable pair | Loaded retained pair | Tied maximum | Success [95% CI] |
|---|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 97.53 | 43.60 | 73.99 | 26.01 | 45.26 [42.28, 48.18] |
| kernel | 91.86 | 69.71 | 82.55 | 17.45 | 70.87 [68.57, 73.02] |
| Fitted future regret | 97.88 | 72.90 | 89.38 | 10.62 | 73.73 [71.52, 75.84] |
| Fitted fixed survivors | 76.05 | 47.36 | 74.33 | 25.67 | 50.34 [48.34, 52.39] |
| Neural imitation, supervised start | 94.46 | 59.03 | 73.86 | 26.14 | 61.50 [59.40, 63.46] |
| Neural imitation, random start | 99.10 | 44.30 | 63.90 | 36.10 | 47.92 [45.65, 50.06] |

## Paired success comparisons

Differences subtract the comparator from the named policy in percentage points. All methods use the same evaluation inventories. Training data access, representation, compute and initialization can differ. Fitted tables enumerate feasible pairs. The peak and coverage rules use task knowledge. Full history exceeds the two-slot budget.

### kernel

| Comparator | Success (%) | Difference [95% CI] | Result |
|---|---:|---:|---|
| Tuned sampled policy gradient | 45.26 | +25.61 [+23.28, +27.92] | better |
| Fitted future regret | 73.73 | -2.86 [-3.85, -1.89] | worse |
| Fitted fixed survivors | 50.34 | +20.52 [+17.83, +23.09] | better |
| Fitted KL regret | 72.94 | -2.07 [-2.96, -1.18] | worse |
| Neural imitation, supervised start | 61.50 | +9.37 [+7.78, +10.86] | better |
| Exact regret, supervised start | 58.86 | +12.00 [+10.34, +13.62] | better |
| Exact regret, random start | 48.28 | +22.58 [+20.32, +24.83] | better |
| Neural imitation, random start | 47.92 | +22.95 [+20.59, +25.29] | better |
| Supervised initialization | 38.60 | +32.26 [+30.44, +33.99] | better |
| Cached sampled regret, supervised start, K=4 | 56.37 | +14.50 [+12.77, +16.13] | better |
| Cached sampled regret, supervised start, K=40 | 58.11 | +12.76 [+10.97, +14.47] | better |
| Cached sampled regret, random start, K=4 | 48.31 | +22.56 [+20.44, +24.67] | better |
| Cached sampled regret, random start, K=40 | 48.24 | +22.62 [+20.40, +24.84] | better |
| Two-byte GRU | 10.88 | +59.99 [+57.66, +62.15] | better |
| Coverage rule | 72.11 | -1.24 [-4.31, +1.79] | inconclusive |
| Peak rule | 76.12 | -5.26 [-6.92, -3.63] | worse |
| Arrival model | 75.32 | -4.45 [-5.42, -3.45] | worse |
| FIFO | 11.10 | +59.77 [+57.50, +61.86] | better |
| Reservoir | 13.75 | +57.12 [+54.83, +59.29] | better |
| Recent only | 7.84 | +63.03 [+60.66, +65.27] | better |
| Full history | 92.79 | -21.92 [-23.51, -20.28] | worse |

## Training work and individual fits

Counts are per fit. Elapsed training time excludes queue time. The tuned policy's original logs did not record peak resident memory.

| Method | Seed | Success (%) | Parameters | Decisions | Requests | Forecasts | Seconds | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 17 | 45.90 | 52,481 | 15,482,880 | 1,105,920 | 117,524 | 127.8 | — |
| Tuned sampled policy gradient | 29 | 45.36 | 52,481 | 15,482,880 | 1,105,920 | 117,257 | 124.7 | — |
| Tuned sampled policy gradient | 43 | 44.52 | 52,481 | 15,482,880 | 1,105,920 | 128,035 | 220.9 | — |
| kernel | 17 | 69.90 | 16,849 | 1,548,288 | 110,592 | 80,237 | 23.3 | 942.2 |
| kernel | 29 | 71.01 | 16,849 | 1,548,288 | 110,592 | 80,932 | 25.3 | 943.5 |
| kernel | 43 | 71.69 | 16,849 | 1,548,288 | 110,592 | 80,827 | 27.4 | 941.6 |
