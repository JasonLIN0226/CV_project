# Sampled values on modified FetchSlide

Exploratory replay on 64 previously inspected physical setups with 128 inventories each. We verified the greedy commands against the frozen planner and their outcomes against the simulator archive. No new physical outcomes were collected for this comparison.

Each rate averages inventories and available fixed fits within a setup. We resample the 64 setups jointly 20,000 times with seed 190920. Intervals are pointwise and conditional on the fits. They exclude uncertainty from model selection and multiple comparisons.

## What survives in two slots?

All rates are over every inventory, in percent. A viable pair would succeed if both retained pucks were loaded. Missing either role counts as a nonviable pair. The planner can choose any of the 64 loads, so actual success can differ from pair viability.

| Method | Both roles | Viable pair | Loaded retained pair | Tied maximum | Success [95% CI] |
|---|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 97.53 | 43.60 | 73.99 | 26.01 | 45.26 [42.28, 48.18] |
| ac | 59.51 | 31.49 | 44.85 | 55.15 | 36.93 [34.08, 39.66] |
| fqi | 72.57 | 30.81 | 49.67 | 50.33 | 36.34 [33.64, 38.91] |
| corrected | 80.22 | 54.84 | 70.65 | 29.35 | 57.32 [55.73, 58.86] |
| Fitted future regret | 97.88 | 72.90 | 89.38 | 10.62 | 73.73 [71.52, 75.84] |
| Fitted fixed survivors | 76.05 | 47.36 | 74.33 | 25.67 | 50.34 [48.34, 52.39] |
| Neural imitation, supervised start | 94.46 | 59.03 | 73.86 | 26.14 | 61.50 [59.40, 63.46] |
| Neural imitation, random start | 99.10 | 44.30 | 63.90 | 36.10 | 47.92 [45.65, 50.06] |

## Paired success comparisons

Differences subtract the comparator from the named policy in percentage points. All methods use the same evaluation inventories. Training data access, representation, compute and initialization can differ. Fitted tables enumerate feasible pairs. The peak and coverage rules use task knowledge. Full history exceeds the two-slot budget.

### ac

| Comparator | Success (%) | Difference [95% CI] | Result |
|---|---:|---:|---|
| Tuned sampled policy gradient | 45.26 | -8.33 [-12.35, -4.28] | worse |
| fqi | 36.34 | +0.58 [-1.47, +2.61] | inconclusive |
| corrected | 57.32 | -20.40 [-23.60, -17.23] | worse |
| Fitted future regret | 73.73 | -36.80 [-40.30, -33.44] | worse |
| Fitted fixed survivors | 50.34 | -13.42 [-15.73, -11.11] | worse |
| Fitted KL regret | 72.94 | -36.01 [-39.41, -32.66] | worse |
| Neural imitation, supervised start | 61.50 | -24.57 [-27.92, -21.32] | worse |
| Exact regret, supervised start | 58.86 | -21.94 [-25.20, -18.71] | worse |
| Exact regret, random start | 48.28 | -11.36 [-15.15, -7.56] | worse |
| Neural imitation, random start | 47.92 | -10.99 [-13.24, -8.76] | worse |
| Supervised initialization | 38.60 | -1.68 [-4.43, +1.08] | inconclusive |
| Cached sampled regret, supervised start, K=4 | 56.37 | -19.44 [-23.04, -15.93] | worse |
| Cached sampled regret, supervised start, K=40 | 58.11 | -21.18 [-24.63, -17.82] | worse |
| Cached sampled regret, random start, K=4 | 48.31 | -11.38 [-15.14, -7.64] | worse |
| Cached sampled regret, random start, K=40 | 48.24 | -11.32 [-15.07, -7.57] | worse |
| Two-byte GRU | 10.88 | +26.05 [+23.32, +28.67] | better |
| Coverage rule | 72.11 | -35.18 [-38.05, -32.35] | worse |
| Peak rule | 76.12 | -39.20 [-42.42, -35.89] | worse |
| Arrival model | 75.32 | -38.39 [-42.02, -34.80] | worse |
| FIFO | 11.10 | +25.83 [+23.00, +28.52] | better |
| Reservoir | 13.75 | +23.18 [+20.19, +26.07] | better |
| Recent only | 7.84 | +29.09 [+26.25, +31.83] | better |
| Full history | 92.79 | -55.86 [-59.05, -52.57] | worse |

### fqi

| Comparator | Success (%) | Difference [95% CI] | Result |
|---|---:|---:|---|
| Tuned sampled policy gradient | 45.26 | -8.92 [-12.80, -5.04] | worse |
| ac | 36.93 | -0.58 [-2.61, +1.47] | inconclusive |
| corrected | 57.32 | -20.98 [-24.02, -18.02] | worse |
| Fitted future regret | 73.73 | -37.39 [-40.84, -34.06] | worse |
| Fitted fixed survivors | 50.34 | -14.00 [-16.55, -11.54] | worse |
| Fitted KL regret | 72.94 | -36.59 [-39.90, -33.35] | worse |
| Neural imitation, supervised start | 61.50 | -25.15 [-28.42, -21.98] | worse |
| Exact regret, supervised start | 58.86 | -22.52 [-25.86, -19.30] | worse |
| Exact regret, random start | 48.28 | -11.94 [-15.43, -8.48] | worse |
| Neural imitation, random start | 47.92 | -11.57 [-13.74, -9.40] | worse |
| Supervised initialization | 38.60 | -2.26 [-4.77, +0.15] | inconclusive |
| Cached sampled regret, supervised start, K=4 | 56.37 | -20.02 [-23.55, -16.56] | worse |
| Cached sampled regret, supervised start, K=40 | 58.11 | -21.77 [-25.20, -18.47] | worse |
| Cached sampled regret, random start, K=4 | 48.31 | -11.96 [-15.46, -8.50] | worse |
| Cached sampled regret, random start, K=40 | 48.24 | -11.90 [-15.40, -8.47] | worse |
| Two-byte GRU | 10.88 | +25.46 [+22.78, +27.95] | better |
| Coverage rule | 72.11 | -35.76 [-38.56, -33.05] | worse |
| Peak rule | 76.12 | -39.78 [-43.01, -36.62] | worse |
| Arrival model | 75.32 | -38.97 [-42.48, -35.53] | worse |
| FIFO | 11.10 | +25.25 [+22.54, +27.82] | better |
| Reservoir | 13.75 | +22.60 [+19.82, +25.20] | better |
| Recent only | 7.84 | +28.51 [+25.79, +31.08] | better |
| Full history | 92.79 | -56.44 [-59.58, -53.30] | worse |

### corrected

| Comparator | Success (%) | Difference [95% CI] | Result |
|---|---:|---:|---|
| Tuned sampled policy gradient | 45.26 | +12.06 [+9.42, +14.66] | better |
| ac | 36.93 | +20.40 [+17.23, +23.60] | better |
| fqi | 36.34 | +20.98 [+18.02, +24.02] | better |
| Fitted future regret | 73.73 | -16.41 [-18.03, -14.71] | worse |
| Fitted fixed survivors | 50.34 | +6.98 [+4.67, +9.20] | better |
| Fitted KL regret | 72.94 | -15.61 [-17.07, -14.05] | worse |
| Neural imitation, supervised start | 61.50 | -4.17 [-5.61, -2.72] | worse |
| Exact regret, supervised start | 58.86 | -1.54 [-3.40, +0.37] | inconclusive |
| Exact regret, random start | 48.28 | +9.04 [+6.75, +11.29] | better |
| Neural imitation, random start | 47.92 | +9.41 [+7.17, +11.59] | better |
| Supervised initialization | 38.60 | +18.72 [+17.37, +20.05] | better |
| Cached sampled regret, supervised start, K=4 | 56.37 | +0.96 [-0.90, +2.84] | inconclusive |
| Cached sampled regret, supervised start, K=40 | 58.11 | -0.79 [-2.52, +0.96] | inconclusive |
| Cached sampled regret, random start, K=4 | 48.31 | +9.02 [+6.82, +11.20] | better |
| Cached sampled regret, random start, K=40 | 48.24 | +9.08 [+6.83, +11.31] | better |
| Two-byte GRU | 10.88 | +46.44 [+44.84, +47.99] | better |
| Coverage rule | 72.11 | -14.78 [-17.60, -11.99] | worse |
| Peak rule | 76.12 | -18.80 [-20.32, -17.13] | worse |
| Arrival model | 75.32 | -17.99 [-19.83, -16.06] | worse |
| FIFO | 11.10 | +46.23 [+44.66, +47.72] | better |
| Reservoir | 13.75 | +43.58 [+41.96, +45.19] | better |
| Recent only | 7.84 | +49.49 [+47.84, +51.10] | better |
| Full history | 92.79 | -35.46 [-37.26, -33.37] | worse |

## Training work and individual fits

Counts are per fit. Elapsed training time excludes queue time. The tuned policy's original logs did not record peak resident memory.

| Method | Seed | Success (%) | Parameters | Decisions | Requests | Forecasts | Seconds | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned sampled policy gradient | 17 | 45.90 | 52,481 | 15,482,880 | 1,105,920 | 117,524 | 127.8 | — |
| Tuned sampled policy gradient | 29 | 45.36 | 52,481 | 15,482,880 | 1,105,920 | 117,257 | 124.7 | — |
| Tuned sampled policy gradient | 43 | 44.52 | 52,481 | 15,482,880 | 1,105,920 | 128,035 | 220.9 | — |
| ac | 17 | 32.80 | 25,025 | 15,482,880 | 1,105,920 | 909,420 | 213.3 | 811.4 |
| ac | 29 | 37.50 | 25,025 | 15,482,880 | 1,105,920 | 900,553 | 192.8 | 801.3 |
| ac | 43 | 40.48 | 25,025 | 15,482,880 | 1,105,920 | 928,988 | 183.3 | 808.3 |
| fqi | 17 | 48.43 | 25,025 | 15,482,880 | 1,105,920 | 823,888 | 91.9 | 647.7 |
| fqi | 29 | 31.88 | 25,025 | 15,482,880 | 1,105,920 | 850,139 | 91.9 | 648.3 |
| fqi | 43 | 28.72 | 25,025 | 15,482,880 | 1,105,920 | 893,155 | 188.5 | 645.6 |
| corrected | 17 | 60.08 | 25,025 | 15,482,880 | 1,105,920 | 199,643 | 305.9 | 815.4 |
| corrected | 29 | 65.80 | 25,025 | 15,482,880 | 1,105,920 | 232,702 | 326.5 | 811.9 |
| corrected | 43 | 46.09 | 25,025 | 15,482,880 | 1,105,920 | 172,295 | 311.7 | 811.6 |
