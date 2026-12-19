# FetchPush · numerical appendix

[Overview](README.md) · [Controls](controls.md) · [Reproduction](reproduction.md)

The four columns use the same delivery outcomes. Instrument uses the yaw sensor. Camera replaces it with a measured image angle. Reseated adds placement error to the instrumented setup. Both uses the camera with placement error. Success is a percentage. Differences are points with 95% paired fixture intervals.

| Controller | Instrument | Camera | Reseated | Both |
|---|---:|---:|---:|---:|
| Prior | 45.14 | 45.14 | 45.14 | 45.14 |
| Geometry | 45.36 | 45.36 | 45.36 | 45.36 |
| Reactive | 50.51 | 50.51 | 50.51 | 50.51 |
| No records | 45.08 | 45.08 | 45.08 | 45.08 |
| First two | 59.20 | 58.68 | 58.20 | 57.90 |
| Last two | 59.79 | 59.41 | 58.18 | 57.94 |
| First and last | 59.07 | 58.73 | 57.76 | 57.42 |
| Reservoir | 58.34 | 58.36 | 57.59 | 57.45 |
| Latest per face | 61.11 | 60.88 | 59.55 | 59.34 |
| Largest rotations | 61.05 | 60.88 | 60.75 | 60.72 |
| Command priority per face | 61.86 | 61.27 | 60.71 | 60.10 |
| Largest rotation per face | 62.82 | 62.45 | 62.44 | 62.13 |
| Additive response | 61.78 | 62.00 | 61.85 | 61.85 |
| Recurrent | 65.60 | 65.05 | 64.74 | 64.18 |
| Projected pair | 65.30 | 65.09 | 63.64 | 63.07 |
| Full history | 66.77 | 66.60 | 65.91 | 65.24 |
| Advance request | 64.81 | 64.69 | 63.75 | 63.21 |
| Privileged shared subset | 70.32 | 70.19 | 70.06 | 69.89 |

## Paired differences

| Setting | Full − recent | Recovery | Pair − strongest simple | Shared subset ceiling − strongest simple | Perfect action − strongest simple |
|---|---:|---:|---:|---:|---:|
| Instrument | +21.42 [+19.97, +22.80] | 93.1% | -0.30 [-0.68, +0.07] | +4.72 [+4.17, +5.30] | +7.49 [+6.74, +8.29] |
| Camera | +21.24 [+19.87, +22.55] | 92.9% | +0.04 [-0.34, +0.43] | +5.14 [+4.64, +5.68] | +8.04 [+7.32, +8.80] |
| Reseated | +20.55 [+19.29, +21.75] | 89.0% | -1.10 [-1.53, -0.66] | +5.32 [+4.67, +6.02] | +8.35 [+7.49, +9.26] |
| Both | +19.88 [+18.69, +21.01] | 89.1% | -1.11 [-1.67, -0.56] | +5.71 [+5.11, +6.37] | +8.91 [+8.11, +9.75] |

## Scores by seed

| Setting | Seed | Set model, full | Projected pair | GRU | Pair minus GRU |
|---|---:|---:|---:|---:|---:|
| Instrument | 17 | 66.78 | 65.42 | 65.65 | -0.23 [-0.78, +0.30] |
| Instrument | 29 | 66.75 | 65.44 | 65.54 | -0.10 [-0.56, +0.34] |
| Instrument | 43 | 66.79 | 65.05 | 65.60 | -0.56 [-1.11, +0.00] |
| Camera | 17 | 66.64 | 65.35 | 65.25 | +0.09 [-0.41, +0.60] |
| Camera | 29 | 66.62 | 65.09 | 64.93 | +0.16 [-0.36, +0.66] |
| Camera | 43 | 66.53 | 64.83 | 64.95 | -0.13 [-0.67, +0.42] |
| Reseated | 17 | 66.02 | 63.98 | 64.90 | -0.91 [-1.46, -0.35] |
| Reseated | 29 | 65.81 | 63.59 | 64.49 | -0.90 [-1.52, -0.32] |
| Reseated | 43 | 65.89 | 63.34 | 64.84 | -1.49 [-2.08, -0.90] |
| Both | 17 | 65.32 | 63.50 | 64.34 | -0.84 [-1.46, -0.20] |
| Both | 29 | 65.34 | 62.96 | 63.87 | -0.90 [-1.63, -0.23] |
| Both | 43 | 65.06 | 62.75 | 64.33 | -1.57 [-2.28, -0.93] |

## Primary sensor at four tolerances

The no-history baseline uses geometry at the first three tolerances. At the strictest threshold the empty-memory world model wins the no-history comparison.

| Position, heading | Best without history | Perfect state | Full | Pair | GRU | Full − best without history | Pair − GRU | Shared ceiling − GRU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [30 mm, 10°](scores_30_10.json) | 45.36 | 73.09 | 66.77 | 65.30 | 65.60 | +21.42 [+19.97, +22.80] | -0.30 [-0.68, +0.07] | +4.72 [+4.17, +5.30] |
| [20 mm, 10°](scores_20_10.json) | 25.39 | 49.54 | 41.55 | 40.20 | 39.92 | +16.15 [+14.50, +17.71] | +0.28 [-0.15, +0.71] | +5.86 [+5.30, +6.44] |
| [30 mm, 5°](scores_30_5.json) | 28.48 | 56.55 | 48.29 | 47.14 | 47.16 | +19.81 [+18.91, +20.69] | -0.02 [-0.39, +0.34] | +5.08 [+4.61, +5.55] |
| [20 mm, 5°](scores_20_5.json) | 16.59 | 35.83 | 29.76 | 28.87 | 29.14 | +13.18 [+12.38, +13.95] | -0.26 [-0.53, +0.00] | +3.32 [+2.85, +3.78] |

## Replace the evidence while holding the delivery fixed

Compare success using the right calibration to a donor drawn uniformly, including self. The load axes are relative to the requested face. These interventions overlap and do not sum to the joint effect. An actively misleading memory can be worse than having none.

| Sensor | Control | Lateral position | Longitudinal position | Surface | All |
|---|---|---:|---:|---:|---:|
| Instrument | Projected pair | +25.12 [+24.00, +26.25] | +1.77 [+1.44, +2.09] | +8.35 [+7.38, +9.31] | +28.16 [+27.16, +29.13] |
| Instrument | Recurrent | +25.09 [+23.82, +26.35] | +1.99 [+1.63, +2.34] | +8.21 [+7.24, +9.17] | +27.95 [+26.84, +29.06] |
| Instrument | Additive response | +23.26 [+21.87, +24.61] | +1.95 [+1.66, +2.25] | +1.48 [+0.91, +2.08] | +24.14 [+22.84, +25.44] |
| Instrument | Full history | +26.73 [+25.45, +28.00] | +2.31 [+1.97, +2.66] | +9.48 [+8.41, +10.57] | +29.99 [+28.85, +31.10] |
| Camera | Projected pair | +24.77 [+23.65, +25.88] | +1.79 [+1.50, +2.10] | +7.84 [+6.94, +8.74] | +27.66 [+26.69, +28.60] |
| Camera | Recurrent | +24.58 [+23.36, +25.79] | +1.95 [+1.62, +2.28] | +7.26 [+6.40, +8.11] | +26.98 [+25.89, +28.07] |
| Camera | Additive response | +23.36 [+22.03, +24.66] | +1.92 [+1.59, +2.26] | +1.67 [+1.07, +2.30] | +24.23 [+22.95, +25.49] |
| Camera | Full history | +26.45 [+25.24, +27.65] | +2.25 [+1.91, +2.58] | +8.95 [+7.88, +10.01] | +29.47 [+28.38, +30.53] |
| Reseated | Projected pair | +23.89 [+22.83, +24.94] | +1.84 [+1.56, +2.11] | +7.12 [+6.26, +7.97] | +26.60 [+25.70, +27.47] |
| Reseated | Recurrent | +24.21 [+23.00, +25.39] | +1.93 [+1.63, +2.24] | +7.51 [+6.53, +8.49] | +26.95 [+25.87, +27.98] |
| Reseated | Additive response | +23.23 [+21.98, +24.46] | +1.99 [+1.61, +2.36] | +1.87 [+1.31, +2.48] | +24.26 [+23.16, +25.36] |
| Reseated | Full history | +26.00 [+24.80, +27.17] | +2.14 [+1.86, +2.43] | +8.43 [+7.47, +9.40] | +28.92 [+27.87, +29.94] |
| Both | Projected pair | +23.23 [+22.19, +24.23] | +1.81 [+1.56, +2.05] | +6.58 [+5.72, +7.44] | +25.83 [+24.95, +26.68] |
| Both | Recurrent | +23.65 [+22.50, +24.76] | +1.89 [+1.61, +2.16] | +6.71 [+5.80, +7.64] | +26.03 [+24.99, +27.03] |
| Both | Additive response | +23.22 [+21.96, +24.48] | +1.93 [+1.57, +2.27] | +1.89 [+1.33, +2.50] | +24.14 [+23.01, +25.28] |
| Both | Full history | +25.28 [+24.12, +26.39] | +2.06 [+1.81, +2.30] | +7.70 [+6.78, +8.61] | +28.00 [+27.01, +28.96] |

## Which part changed with placement?

See [the diagnostic design](selection.md). Rows are measurement channels. In Sij, i indicates the source of the chosen IDs and j the source of the stored measurements. The value 0 uses the original setup and 1 introduces the placement change.

| Channel | S00 | S01 | S10 | S11 | Pair changed | Change in pair − GRU |
|---|---:|---:|---:|---:|---:|---:|
| direct | 65.30 | 62.53 | 63.60 | 63.64 | 69.29 | -0.81 [-1.36, -0.24] |
| rgb | 65.09 | 62.31 | 63.24 | 63.07 | 69.60 | -1.15 [-1.86, -0.47] |

| Channel | ID contribution | Content contribution | Interaction | Total |
|---|---:|---:|---:|---:|
| direct | -0.30 [-0.63, +0.05] | -1.37 [-1.85, -0.89] | +2.80 [+2.20, +3.40] | -1.66 [-2.26, -1.06] |
| rgb | -0.54 [-0.92, -0.18] | -1.47 [-1.95, -1.00] | +2.61 [+2.05, +3.13] | -2.02 [-2.72, -1.34] |

The contributions average the two orders of changing the inputs. They sum to the total and each already includes half the interaction. Changing only the selected identities in the perturbed camera condition gives +0.76 [+0.23, +1.25] points.
