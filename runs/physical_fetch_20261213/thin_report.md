# FetchSlide collision · fixed samples across all eight trials

Keeping 12 fixed displacements per trial preserved virtually all observed success at both rounded precisions. With simulator or float32 storage, even a controller allowed to inspect all physical outcomes could improve over this control by only **6.25 points** on these development fixtures. That falls below the 10-point E3 requirement.

[Protocol](thin.md) · [Scores, action logs and byte hashes](thin.json) · [Original motion study](impact_probes_report.md)

## What fits

Each retained record stores one byte for object and speed plus eight gripper displacements at ticks 3–10 and four puck displacements at ticks 5, 10, 16 and 26. The packed records are the only persistent history. At decision time they reconstruct a mask and values for physics estimation. The current resting fixture remains visible. Every arm uses the same outcome model and planner. The fixed sampling rule uses no goal or hidden state.

| Format | Two-trial limit (B) | Eight sparse (B) | Eight complete (B) | Full success (%) | Sparse success (%) | Sparse − full (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Simulator | 834 | 776 | 3336 | 75.88 | 77.82 | 1.94 [0.93, 3.01] |
| Float32 | 418 | 392 | 1672 | 75.00 | 77.82 | 2.82 [1.57, 4.17] |
| 0.1 mm | 210 | 200 | 840 | 71.34 | 70.88 | -0.46 [-1.67, 0.74] |
| 1 mm | 210 | 200 | 840 | 65.14 | 64.91 | -0.23 [-1.44, 0.97] |

The complete-history reference uses 52 numeric values per trial. Each comparison uses its own native byte limit. Float32 conversion applies to relative displacement before deriving features. Integer storage uses signed 16-bit counts.

## Could another policy clear the development margin?

The recent reference achieved 52.13%, the same model with true profiles achieved 81.67%, and choosing the best archived command for every goal achieved 84.07%. Only the last is a hard ceiling within the fixed command set.

| Format | Full − recent (pp) | Sparse − recent (pp) | True profiles − sparse (pp) | Physical ceiling − sparse (pp) |
|---|---:|---:|---:|---:|
| Simulator | 23.75 [20.65, 26.94] | 25.69 [22.50, 28.89] | 3.84 [2.55, 5.32] | 6.25 [4.63, 8.10] |
| Float32 | 22.87 [19.49, 26.30] | 25.69 [22.50, 28.89] | 3.84 [2.55, 5.32] | 6.25 [4.63, 8.10] |
| 0.1 mm | 19.21 [16.11, 22.31] | 18.75 [15.56, 21.99] | 10.79 [8.52, 13.24] | 13.19 [10.65, 15.93] |
| 1 mm | 13.01 [9.72, 16.30] | 12.78 [9.44, 16.06] | 16.76 [14.31, 19.35] | 19.17 [16.53, 22.04] |

At 1 mm the full-history point estimate misses the 15-point gain over recent. At 0.1 mm full history passes that point threshold and the ceiling leaves room for 10 points. The ceiling assumes the answer is known in advance. It offers no evidence that a causal policy can attain that score. These checks alone cannot qualify the task.

## Calibration and inference

The primary sparse inverse learns from the 12 retained values with the original training labels, masks, fitting procedure and seed. The interpolated sensitivity reconstructs the 26-tick trajectory before applying the original feature extractor. The refitted and untouched inverse columns distinguish recalibration from reuse of the original full-history estimator. All four arms share the same frozen final outcome model.

| Format | Sparse friction MAE | Sparse mass MAE (kg) | Interpolated, refitted (%) | Interpolated, untouched (%) | Sparse write (µs) | Sparse decision (µs) | Full decision (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simulator | 0.0046 | 0.184 | 76.94 | 71.48 | 0.9 | 72.5 | 85.1 |
| Float32 | 0.0046 | 0.184 | 76.90 | 70.79 | 0.8 | 71.5 | 81.6 |
| 0.1 mm | 0.0045 | 0.324 | 70.79 | 68.19 | 1.0 | 68.4 | 88.6 |
| 1 mm | 0.0042 | 0.460 | 64.72 | 65.05 | 1.0 | 70.4 | 83.8 |

Timings are local CPU batch times divided by 432 profiles. Decisions include decoding, inverse estimation and scoring all 16 commands for all five goals. The JSON separates training, packing and decision time. Fitted models are held fixed for the paired intervals, which resample 48 whole fixtures 20,000 times at seed 191223.

Sampling times followed an exploratory check on these same development fixtures. The estimation models use privileged training labels. These controls make no independent validation or selector-learning claim.

## Reproduce

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetch_thin.py
```
