# FetchSlide with replaceable surfaces

**Keep this as a training control.** In staggered replacement, using the maintenance calendar raised projected two-record success from 49.13% to 59.35%. A simpler rule that used the same calendar reached 59.34%. None of the six schedules met the ten-point separation criterion. No new launches, development evaluation or selector training followed.

![The calendar matters most when both patches change. A simple two-record policy stays competitive throughout.](schedule.png)

## What changed

Use [the same tilted table](../slide_next_20261214/tracks.png). The robot takes eight calibration shots before learning the delivery goal. Between shots it resets to the same pose. A public schedule specifies when either sliding patch gets replaced. The new friction is unknown. The final physical alternatives, target distribution and 16 possible release commands are identical across schedules. We replayed measured configurations from 48 training fixtures, with each forecast model built from the other three folds. This tests scheduled maintenance. There is no continuous belt simulation or hidden change detection.

| Delivery success (%) | Full history | Projected pair | Goal coverage | Two-byte filter | FIFO |
|---|---:|---:|---:|---:|---:|
| No changes | 67.42 | 63.74 | 64.50 | 61.49 | 57.90 |
| One patch after 6 | 60.01 | 59.64 | 59.68 | 57.35 | 57.90 |
| One after 3, other after 6 | 58.98 | 59.35 | 59.34 | 57.64 | 57.90 |
| Both after 6 | 54.95 | 57.15 | 57.63 | 54.69 | 57.90 |

The one-patch and staggered rows average both orientations equally. The recent-only model achieved 36.43%. The privileged best common action reached 46.09% and the best action per physical state reached 87.70%. In 95.05% of fixture–goal pairs no single release was optimal for every possible final surface. The fitted full-history model can misuse old evidence, so a bounded policy can beat its measured performance.

## What the staggered result tells us

- With the **same deployment world model**, changing only which records were kept improved success by 4.94 points [3.99, 5.85]. Using the calendar at both stages added 10.22 [8.75, 11.71] over ignoring it throughout. The two-byte system identification filter also gained 9.39 [8.28, 10.52] by resetting the changed patch.
- Projection evaluates the actions recommended by each pair against all three available observations. Coverage uses only individual records' forecast success by goal. Projection minus coverage was +0.01 points [−0.82, 0.87]. Projection minus FIFO was +1.45 [0.44, 2.51]. With both patches replaced together, FIFO won by 0.75 [0.23, 1.28].
- Projection retained 33.47% of its records from before the second replacement but only 2.32% from before the first. The first three shots alone yielded 36.55%. The last two shots carry almost all the useful information in this interface. A retrospective pair chosen with outcomes could reach 73.42%, which leaves mathematical headroom without identifying a causal policy able to realize it.

## Scope and checks

All bounded controllers hold two bytes including timing metadata. The filter uses one byte per patch to index 253 probability triples on a grid of step 1/21. It estimates response-class frequencies using the crossed training design. No test material labels enter decisions. The intervals are 20,000 paired whole-fixture bootstrap draws conditional on the fitted models. The four folds share training fixtures, so the intervals are descriptive. The qualification screen stopped before fitting a recurrent baseline.

The [audit](audit.json) checked 186,624 scheduled sensor readings, replayed 559,872 selected goal outcomes and compared 1,353,024 likelihood weights against explicit old/new enumeration. The largest relative discrepancy was below 10⁻¹⁵. All 3,888 simultaneous-replacement cases gave the same final filter state regardless of the earlier surfaces when final conditions matched.

[Prospective design](protocol.md) · [All results and source hashes](pilot.json) · [Original training bank and environment](../slide_next_20261214/reproduction.md)

To reproduce, use the original banks and a clean output directory containing only this study's design file. Run from the repository root with the earlier FetchSlide dependencies.

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/evaluate/slide_change.py
python scripts/evaluate/slide_change_audit.py
python scripts/evaluate/slide_change_plot.py
```
