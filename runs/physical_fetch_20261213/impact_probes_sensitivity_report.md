# FetchSlide · where precision matters

Post hoc [sensor check](impact_probes_sensitivity.md) on the same 48 development fixtures. The original eight-probe forecast and both primary motion estimates reproduced exactly. Every row uses the same frozen decision model with visible fixture and a separately fitted inverse model. The sensors vary only in their forward displacement histories.

## Identification and task success

| Measurements | Friction MAE | Mass MAE (kg) | Success (%) | Gain over recent (pp) | Gain from correcting masses (pp) |
|---|---:|---:|---:|---:|---:|
| Both, simulator precision | 0.0021 | 0.253 | 75.88 [72.36, 79.26] | 23.75 [20.65, 26.94] | 5.97 [4.35, 7.73] |
| Both, 1 mm | 0.0020 | 0.435 | 65.14 [61.57, 68.52] | 13.01 [9.72, 16.30] | 16.53 [14.07, 19.17] |
| Puck only | 0.0017 | 0.465 | 64.58 [61.11, 67.82] | 12.45 [8.98, 15.88] | 17.18 [14.49, 19.95] |
| Gripper only | 0.0319 | 0.193 | 60.97 [56.90, 64.95] | 8.84 [5.69, 11.99] | -0.65 [-2.31, 1.11] |
| Both, 0.1 mm | 0.0023 | 0.327 | 71.34 [68.01, 74.54] | 19.21 [16.11, 22.31] | 10.19 [8.24, 12.22] |
| Both, 0.5 mm | 0.0019 | 0.402 | 67.36 [64.03, 70.56] | 15.23 [11.81, 18.61] | 14.26 [11.90, 16.62] |
| Puck at 1 mm, gripper precise | 0.0022 | 0.243 | 75.42 [71.85, 78.84] | 23.29 [20.05, 26.62] | 6.39 [4.58, 8.43] |
| Gripper at 1 mm, puck precise | 0.0017 | 0.440 | 65.46 [61.94, 68.75] | 13.33 [10.05, 16.53] | 16.39 [13.84, 19.07] |

## Relative to both displacement histories at 1 mm

Restoring full precision for just the gripper changes success by 10.28 [8.61, 11.99] pp. Restoring full precision for just the puck changes success by 0.32 [-0.60, 1.34] pp. Rounding both to 0.1 mm or 0.5 mm changes success by 6.20 [4.72, 7.73] pp or 2.22 [0.79, 3.66] pp, respectively.

Brackets give 95% intervals from 20,000 paired whole-fixture bootstrap samples at seed 191223. The rounding intervention does not model stochastic noise or imply a real sensor requirement. No selector was trained. [Receipt](impact_probes_sensitivity.json)

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
/private/tmp/cvwm-fetch-env/bin/python -B runs/physical_fetch_20261213/impact_probes_sensitivity.py
```
