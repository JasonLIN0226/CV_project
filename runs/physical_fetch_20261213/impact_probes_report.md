# FetchSlide collision · diagnostic of calibration and planning

[Design](impact_probes.md) · [Scores, actions and estimates](impact_probes.json) · [Joint task](collision.md)

The primary eight-probe gain over the resting fixture was **12.78 [9.49, 16.02] pp** from tokens and **23.75 [20.65, 26.94] pp** from motion. The paired improvement from motion over tokens was 10.97 [9.07, 12.92] pp, positive throughout its paired interval. Even with both true profiles, the remaining gap to the physical menu ceiling was 2.41 [1.67, 3.24] pp.

All parameter inputs go to one frozen outcome model trained on the 96 training fixtures. Its inputs include the visible resting geometry, an addition to the primary fixed-prior screen. Single-puck identification also uses training physics labels. Each of the 48 independent development fixtures has nine profile pairs, 16 possible commands and five late goals. This is an unbounded F1 diagnostic. No selection policy was trained.

## What could be gained by knowing the physical parameters?

| Information available | Success (%) | Gain over recent (pp) |
|---|---:|---:|
| Constant training prior, no fixture | 51.67 [47.22, 56.11] | — |
| Recent fixture only | 52.13 [47.87, 56.30] | — |
| Both frictions | 65.79 [62.22, 69.26] | 13.66 [10.09, 17.27] |
| Both masses | 55.51 [50.93, 60.05] | 3.38 [0.97, 5.74] |
| Near profile | 58.47 [53.66, 63.19] | 6.34 [4.03, 8.56] |
| Far profile | 65.05 [61.06, 68.98] | 12.92 [9.40, 16.39] |
| Both complete profiles | 81.67 [78.29, 84.77] | 29.54 [26.53, 32.64] |
| Physical menu ceiling | 84.07 [80.65, 87.18] | — |

Recent averages predictions over all training pairs. The four partial-information rows average over 64 fixed training draws for missing quantities. The constant prior and the physical ceiling are separate reference scores. The ceiling picks the best physical command for each goal using the archived outcomes.

## Identification and action success

Errors are mean absolute log-parameter errors divided by the log-range of the specified parameter, reported as percentages. A lower value means better recovery. Each physical profile counts once in the error, irrespective of how often it occurs in joint launches.

| Probes | Sensor | Friction error (%) | Mass error (%) | Success (%) | Gain over recent (pp) |
|---:|---|---:|---:|---:|---:|
| 8 | Tokens | 2.68 | 26.40 | 64.91 [61.39, 68.19] | 12.78 [9.49, 16.02] |
| 8 | Endpoint | 2.75 | 26.16 | 64.58 [61.16, 67.82] | 12.45 [8.94, 15.93] |
| 8 | Motion | 1.32 | 13.88 | 75.88 [72.36, 79.26] | 23.75 [20.65, 26.94] |
| 8 | Motion at 1 mm | 1.22 | 24.58 | 65.14 [61.57, 68.52] | 13.01 [9.72, 16.30] |
| 16 | Tokens | 1.79 | 25.63 | 65.05 [61.81, 68.06] | 12.92 [9.54, 16.16] |
| 16 | Endpoint | 1.76 | 25.64 | 65.00 [61.62, 68.24] | 12.87 [9.54, 16.11] |
| 16 | Motion | 0.97 | 12.10 | 77.13 [73.84, 80.23] | 25.00 [21.90, 28.10] |
| 16 | Motion at 1 mm | 0.79 | 22.61 | 67.45 [64.17, 70.56] | 15.32 [12.22, 18.38] |

The endpoint retains the final forward displacement at full precision. Motion includes active-puck and gripper x trajectories, finite differences and a sliding deceleration proxy. Rounding applies to each relative displacement before derivatives. At eight probes full-precision motion minus the endpoint was 11.30 [9.40, 13.19] pp. Motion minus rounded motion was 10.74 [9.07, 12.41] pp.

## What if one block of estimates were corrected?

Each entry is the paired change in success (pp) when the specified block is privately replaced with its truth and other estimates stay fixed.

| Probes | Sensor | Frictions | Masses | Near profile | Far profile |
|---:|---|---:|---:|---:|---:|
| 8 | Tokens | -0.42 [-1.25, 0.37] | 16.85 [14.17, 19.68] | 6.81 [4.40, 9.44] | 5.88 [3.24, 8.33] |
| 8 | Endpoint | 0.05 [-0.74, 0.88] | 17.31 [14.72, 20.09] | 7.18 [4.68, 9.95] | 5.88 [3.75, 8.01] |
| 8 | Motion | -0.32 [-0.79, 0.14] | 5.97 [4.35, 7.73] | 2.13 [0.97, 3.47] | 2.13 [0.74, 3.61] |
| 8 | Motion at 1 mm | -0.42 [-0.93, 0.09] | 16.53 [14.07, 19.17] | 7.04 [4.81, 9.58] | 6.94 [4.81, 9.07] |
| 16 | Tokens | -0.46 [-1.11, 0.14] | 16.71 [14.40, 19.12] | 6.76 [4.54, 9.12] | 5.69 [3.24, 8.06] |
| 16 | Endpoint | -0.19 [-0.74, 0.42] | 16.81 [14.21, 19.49] | 6.81 [4.77, 9.07] | 5.37 [3.01, 7.73] |
| 16 | Motion | -0.37 [-0.65, -0.09] | 4.58 [3.38, 5.93] | 1.81 [0.79, 2.87] | 1.76 [0.69, 2.92] |
| 16 | Motion at 1 mm | 0.09 [-0.32, 0.51] | 14.40 [11.99, 16.90] | 6.11 [4.17, 8.15] | 5.60 [3.70, 7.55] |

These corrections can break error correlations. Mass and friction were sampled as a profile within each puck. Corrections describe the fitted model's sensitivity and cannot identify the causal effect of changing one physical constant.

Across all development commands, puck–puck impact occurred in 85.23%, direct robot contact with the far puck in 0.00% and with the near puck in 100.00%. Brackets give 95% percentile intervals from 20,000 whole-fixture bootstrap draws with seed 191223, holding training and model choices fixed.

## Reproduce from the repository root

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetch_impact_probes.py
```
