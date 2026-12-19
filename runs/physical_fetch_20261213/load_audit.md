# FetchSlide load intervention replay and recurrent control

Development only. [Design](load.md) · [Receipts and paired scores](load_audit.json)

## Independent replay

| Split | Exact launches | Total table rows checked | Goal labels | Max COM residual (m) |
|---|---:|---:|---:|---:|
| train | 864 | 13824 | 207360 | 1.40e-16 |
| dev | 432 | 6912 | 103680 | 1.33e-16 |

Recreated each archived reset and visited its nine siblings in reverse. Fresh random seeds chose one launch per sibling, excluding the original duplicate. All replay traces matched exactly. Both before and after each launch the puck’s local center of mass matched the predicted −8, 0 or +8 mm shift. The 2 kg mass, outer shape and inertia tensor passed independent checks. All archived traces reproduced their success labels.

## What information can change the action?

| Extra information | Success gain (pp) | No common optimal launch (%) |
|---|---:|---:|
| Insert given track | 8.40 [7.50, 9.29] | 24.63 [21.99, 27.22] |
| Track given insert | 25.97 [23.38, 28.60] | 66.85 [61.81, 71.90] |
| Both given only the reset | 31.62 [29.26, 34.04] | 90.97 [88.75, 93.19] |

These are separate oracle comparisons. The gains need not add. All successful actions tie and all launches tie for an unreachable goal. The comparisons group siblings with the same reset and goal, holding the known factor fixed.

## Two-byte recurrent control

Each record includes four speed bits, three training-octile bits and either the lateral sign or a zero bit. A quantized GRU stores two bytes after each of eight probes. Its shared weights predict a 16 × 15 success table using training labels. The goal arrives after the probes. The scores average three separately deployed fits (17, 29, 43), each trained for 60 epochs and 840 updates. No learned frame selector was fitted.

| Development metric | Axial + sign | Axial only |
|---|---:|---:|
| Recent (%) | 26.31 [23.15, 29.54] | 26.31 [23.15, 29.54] |
| Full (%) | 64.14 [61.53, 66.73] | 65.32 [62.68, 67.93] |
| Causal pair (%) | 62.96 [60.76, 65.15] | 64.54 [61.99, 67.10] |
| Belief (%) | 55.96 [53.18, 58.81] | 57.93 [55.14, 60.65] |
| GRU (%) | 60.61 [58.07, 63.15] | 61.04 [58.48, 63.60] |
| Causal pair − GRU (pp) | 2.36 [0.87, 3.86] | 3.50 [2.01, 4.95] |
| Full − GRU (pp) | 3.53 [2.10, 4.91] | 4.28 [2.80, 5.83] |

The paired effect of adding the sign to the GRU is -0.43 [-1.06, 0.25] pp. All intervals use 20,000 paired resamples of the 48 development families at seed 191223. They describe variation across families, with training seeds held fixed.

## Reproduce

From the repository root with the local environments installed,

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
audit=scripts/aggregate_results/physical_fetch_load_audit.py
~/miniconda3/envs/pretrain/bin/python -B "$audit" --gru | /private/tmp/cvwm-fetch-env/bin/python -B "$audit" --audit
```

Existing receipts are compared in memory and left unchanged.
