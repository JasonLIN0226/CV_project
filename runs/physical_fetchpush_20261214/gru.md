# FetchPush · two-byte recurrent control across all insert tolerances

At **50 mm / 5° with the coarse sensor**, projection scores 40.23% and the GRU 39.39%, a paired lead of **0.84 [-0.13, 1.77] points**. The earlier 11.02-point upper margin falls to 10.29 with the GRU and to **9.32 [8.62, 10.03]** when a selector must treat identical histories consistently. The tighter point estimate is below the E3 target of 10 points. Its interval still includes 10.

[Insert design](insert.md) · [Controls](controls.md) · [Paired scores and actions](gru.json)

## Recurrent performance and available margin

Success is a percentage. Differences are percentage points with paired 95% whole-fixture intervals. The upper bound uses true outcomes to pick a shared subset of zero, one or two records for all five late goals under the same empirical decoder. It bounds selectors of those records. A learned recurrent state has its own decision head and need not obey that bound.

| mm / ° | Sensor | Projection | GRU | Upper bound | Best control | Projection − best | Upper − best |
|---|---|---:|---:|---:|---|---:|---:|
| 50 / 10 | coarse | 62.64 | 62.26 | 67.96 | GRU | 0.38 [-0.45, 1.16] | 5.70 [4.91, 6.57] |
| 50 / 10 | yaw | 63.29 | 61.81 | 68.63 | GRU | 1.48 [0.68, 2.30] | 6.82 [5.91, 7.81] |
| 50 / 5 | coarse | 40.23 | 39.39 | 49.68 | GRU | 0.84 [-0.13, 1.77] | 10.29 [9.54, 11.07] |
| 50 / 5 | yaw | 44.24 | 40.51 | 49.41 | Goal coverage | 1.13 [0.52, 1.76] | 6.30 [5.60, 7.02] |
| 25 / 10 | coarse | 57.93 | 56.79 | 62.30 | GRU | 1.14 [0.37, 1.87] | 5.51 [4.63, 6.48] |
| 25 / 10 | yaw | 55.86 | 56.18 | 62.67 | GRU | -0.32 [-1.11, 0.48] | 6.49 [5.58, 7.44] |
| 25 / 5 | coarse | 36.30 | 35.21 | 44.26 | Goal coverage | 0.66 [-0.11, 1.48] | 8.63 [7.75, 9.55] |
| 25 / 5 | yaw | 37.89 | 36.17 | 43.92 | Goal coverage | 1.25 [0.59, 1.93] | 7.28 [6.59, 7.99] |

Under the original bound, 1 of 8 point estimates leave at least 10 points. The primary comparison remains 50 mm / 10°. The following tighter calculation is an exploratory E3 check prompted by the remaining 50 mm / 5° cell.

## Pool identical observations before maximizing

Let xᵢ be the complete ordered stream of eight tagged bytes for physical profile i. The selector has neither the resting geometry nor the requested goal during writing. The goal arrives after the last write. For a subset S of at most two trial indices, let Wᵢ(S) count successful goals among all five under the same frozen decoder. There are 37 choices, including the empty subset. The decoder is invariant to the order of the two retained trials. Both bounds use all realized outcomes.

* Original upper bound $U_{\rm profile}=\frac{1}{6480}\sum_i \max_{|S|\le 2} W_i(S)$. This permits different choices for physically distinct profiles that produce the same observations.

* Shared-history upper bound $U_{\rm shared}=\frac{1}{6480}\sum_x \max_{|S|\le 2} \sum_{i\,\colon\,x_i=x} W_i(S)$. All candidates are scored across the same profiles and all goals before choosing one subset for that history.

Any deterministic causal selector of the observed records must make the same final choice for identical input streams. With internal randomness independent of hidden physics, expected wins are a convex combination of the pooled subset totals and hence cannot exceed their maximum. This remains an optimistic bound since it allows seeing the entire stream before choosing and retrieving discarded trials. It applies only to this token interface and subset decoder.

For 50 mm / 5° coarse, 886 streams are distinct among 1,296 profiles. 246 streams occur more than once. Pooling removes 63 of 6,480 profile-goal successes from the upper bound.

| mm / ° | Sensor | Distinct streams | Shared-history upper (%) | Upper − best (pp) |
|---|---|---:|---:|---:|
| 50 / 10 | coarse | 886 | 67.56 | 5.30 [4.53, 6.15] |
| 50 / 10 | yaw | 1,123 | 68.56 | 6.75 [5.84, 7.75] |
| 50 / 5 | coarse | 886 | 48.70 | 9.32 [8.62, 10.03] |
| 50 / 5 | yaw | 1,123 | 49.23 | 6.11 [5.40, 6.87] |
| 25 / 10 | coarse | 928 | 62.07 | 5.28 [4.42, 6.21] |
| 25 / 10 | yaw | 1,123 | 62.53 | 6.35 [5.43, 7.31] |
| 25 / 5 | coarse | 928 | 43.58 | 7.95 [7.15, 8.81] |
| 25 / 5 | yaw | 1,123 | 43.73 | 7.10 [6.40, 7.81] |

The first eight command IDs identify distinct orders across the 48 setups. Every identical history group therefore lies within one setup. In a whole-setup resample every member of that group receives the same multiplicity w. For w ≥ 0, maxₛ w·W(S) = w·maxₛ W(S). Recomputing the pooled maximum for each of 20,000 draws changed zero wins compared with holding the fitted choices fixed. For 50 mm / 5° coarse both procedures give the interval [8.62, 10.03] pp. Reselecting the strongest control within each draw gives [8.59, 10.02] pp. Maximization can be nonregular near ties. This equivalence follows from this sample's support and resampling unit. These percentile ranges describe development sensitivity without guaranteeing population coverage or a pass on new setups.

## Seed checks and direct comparisons

| mm / ° | Sensor | Seed 17 | Seed 29 | Seed 43 | Projection − GRU | Upper − GRU |
|---|---|---:|---:|---:|---:|---:|
| 50 / 10 | coarse | 62.42 | 62.76 | 61.60 | 0.38 [-0.45, 1.16] | 5.70 [4.91, 6.57] |
| 50 / 10 | yaw | 61.76 | 62.11 | 61.56 | 1.48 [0.68, 2.30] | 6.82 [5.91, 7.81] |
| 50 / 5 | coarse | 39.27 | 39.37 | 39.52 | 0.84 [-0.13, 1.77] | 10.29 [9.54, 11.07] |
| 50 / 5 | yaw | 40.62 | 40.48 | 40.43 | 3.73 [2.78, 4.72] | 8.90 [7.88, 9.99] |
| 25 / 10 | coarse | 56.64 | 57.11 | 56.62 | 1.14 [0.37, 1.87] | 5.51 [4.63, 6.48] |
| 25 / 10 | yaw | 56.44 | 56.17 | 55.94 | -0.32 [-1.11, 0.48] | 6.49 [5.58, 7.44] |
| 25 / 5 | coarse | 35.34 | 35.34 | 34.95 | 1.09 [0.25, 1.97] | 9.05 [8.19, 9.97] |
| 25 / 5 | yaw | 36.16 | 35.93 | 36.42 | 1.72 [0.92, 2.54] | 7.75 [6.97, 8.55] |

Both 50 mm / 10° primary cells were retrained from their original seeds. All 38,880 primary command decisions and 7,776 two-byte final states matched exactly. Training settings, paired scores and intervals also matched. Projection memories, commands and all 37 possible subsets were rechecked for every cell.

All 24 fits used eight tagged calibration records and a two-byte recurrent state, 60 epochs, 2,460 updates and 11,944 shared parameters. Training used the same 96 setups. The yaw sensor quantizes yaw at 7.5° and marks invalid trials. The coarse sensor pairs the nearest yaw category with displacement status using the specified radius for that row. Neither sees the requested yaw before writing.

Each result averages successes of individually deployed models across the three seeds. The paired intervals resample the 48 independent setups 20,000 times at seed 191223, keeping each setup's 27 physical variants and five goals together. They condition on the trained models and selected control. The primary tolerance remains 50 mm / 10°. Other rows are sensitivity checks on reused development data. No confirmation case or learned selector was used.

## Reproduce from the repository root

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetchpush_gru.py
```
