# Actual cue survival during sampled training

[Post hoc plan](learning_plan.md) · [Initial policy](exposure.md) · [Matched feedback outcomes](terminal.md)

The recorded frame indices reproduced six CPU runs on the distractor training split. Every epoch loss, cumulative work count and final parameter tensor matched before marker labels were opened. Each optimizer step sampled four paths for each of 64 histories. An epoch has 45 steps. A hit means a marked frame was in a historical slot at the last forecast. The first mixed group contains at least one hit and one miss among four draws.

| Training | World model seed | First step with hit | First mixed group step | Final hit %, epochs 1 / 2 / 5 / 15 / 30 |
|---|---:|---:|---:|---:|
| Mixed | 17 | 71 | 71 | 0.00 / 0.26 / 92.41 / 96.68 / 96.90 |
| Mixed | 29 | 59 | 59 | 0.00 / 0.66 / 97.99 / 93.45 / 97.93 |
| Mixed | 43 | 51 | 51 | 0.00 / 23.67 / 98.81 / 98.14 / 97.22 |
| Terminal | 17 | 51 | 51 | 0.00 / 44.77 / 97.62 / 98.54 / 96.62 |
| Terminal | 29 | 123 | 123 | 0.00 / 0.00 / 99.10 / 98.62 / 96.28 |
| Terminal | 43 | 82 | 82 | 0.00 / 0.12 / 99.22 / 99.10 / 98.45 |

## Where the marker was still present

Averages across three fits. Lags count decisions after the last marked frame first became eligible. The last column counts groups of four paths where a comparison between final hits and misses was possible.

| Training | Epoch | At offer % | +8 | +16 | +32 | Last query | Any final hit, % of groups | Mixed, % of groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 1 | 91.66 | 3.85 | 0.20 | 0.01 | 0.00 | 0.00 | 0.00 |
| Mixed | 2 | 46.22 | 12.96 | 10.28 | 8.61 | 8.20 | 9.18 | 1.90 |
| Mixed | 5 | 99.61 | 98.79 | 98.15 | 96.85 | 96.40 | 96.84 | 0.90 |
| Mixed | 15 | 99.65 | 98.91 | 98.02 | 96.63 | 96.09 | 96.41 | 0.58 |
| Mixed | 30 | 99.78 | 99.33 | 98.76 | 97.82 | 97.35 | 97.47 | 0.27 |
| Terminal | 1 | 95.89 | 5.23 | 0.25 | 0.00 | 0.00 | 0.00 | 0.00 |
| Terminal | 2 | 93.04 | 23.33 | 17.07 | 15.34 | 14.96 | 15.80 | 1.67 |
| Terminal | 5 | 99.88 | 99.57 | 99.41 | 98.92 | 98.65 | 98.85 | 0.36 |
| Terminal | 15 | 99.82 | 99.67 | 99.34 | 98.96 | 98.75 | 98.84 | 0.19 |
| Terminal | 30 | 99.64 | 99.13 | 98.51 | 97.60 | 97.12 | 97.22 | 0.22 |

These counts describe the draws under an evolving policy. Before the first hit, terminal feedback cannot directly compare final retention of the marker against its absence. A shared selector can still update from differences between unmarked pairs. Both marker hits and misses can have unequal costs for other reasons. The timing evidence cannot attribute learning to a particular gradient.
