# FetchPush insert control replay

[Audit script](../../scripts/aggregate_results/physical_fetchpush_controls_check.py) · [Numerical checks and hashes](control_check.json) · [Physical audit](insert_physics.md) · [Control design](controls.md)

The two-byte projection retains most of the useful history signal. Its largest observed advantage over the strongest tested alternative is 2.45 percentage points. None of these comparisons clears the [E3](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) ten-point criterion.

| Sensor | Radius and yaw | Full gain over recent, pp | Recovered | Comparator | Projection lead, pp (95%) | Best shared subset lead, pp (95%) |
|---|---|---:|---:|---|---:|---:|
| Yaw | **50 mm, 10°** | 31.70 | 92.89% | GRU | 1.48 (0.68, 2.30) | 6.82 (5.91, 7.81) |
| Yaw | 50 mm, 5° | 24.37 | 92.46% | Goal coverage | 1.13 (0.52, 1.76) | 6.30 (5.60, 7.02) |
| Yaw | 25 mm, 10° | 27.55 | 92.27% | Goal coverage | 2.45 (1.60, 3.32) | 9.26 (8.53, 9.98) |
| Yaw | 25 mm, 5° | 20.69 | 92.02% | Goal coverage | 1.25 (0.59, 1.93) | 7.28 (6.59, 7.99) |
| Coarse | **50 mm, 10°** | 29.80 | 96.63% | GRU | 0.38 (−0.45, 1.16) | 5.70 (4.91, 6.57) |
| Coarse | 50 mm, 5° | 19.31 | 95.92% | Goal coverage | 1.57 (0.74, 2.42) | 11.02 (9.86, 12.27) |
| Coarse | 25 mm, 10° | 28.87 | 95.19% | Goal coverage | 1.30 (0.68, 1.91) | 5.66 (4.85, 6.51) |
| Coarse | 25 mm, 5° | 18.80 | 92.86% | Goal coverage | 0.66 (−0.11, 1.48) | 8.63 (7.75, 9.55) |

The last column gives an empirical upper bound on the advantage of retaining up to two raw observations with this frozen decoder, action menu and goal weighting. The bound chooses one subset for all five goals after seeing realized outcomes. It also permits retrieving discarded observations. Seven point estimates fall below ten points. Only coarse 50 mm, 5° has a larger point estimate, with a paired interval crossing ten. This diagnostic does not establish feasibility for that case. Other encodings, decoders and new setups can have different limits.

## Verification

- Rebuilt success from final positions and rotations. Distance is strictly below the chosen radius. Yaw error is at most the stated angle, tilt at most 10°, and all workspace checks apply. The coarse input uses the current radius. The yaw measurement ignores radius.
- Used all 27 alternatives of each of 96 training and 48 separate development setups. Matched command order within each setup. The first eight distinct commands determine the records. The goal is hidden during projection. Its update sees two retained records and one incoming record, scores each candidate pair's actions under the triple and averages over five goals. The earliest deletion wins ties. This is a feasible reference with no optimality claim.
- Independently replayed fixed, reservoir, compact and projected writes, the separate goal-known path and the full, prior, recent and exact measurement diagnostics. Calibrated the response model from training outcomes only. The exact measurement diagnostic can inspect the outcomes of probed commands. It assumes deterministic replay and more precise sensing. The fastest rule ranks by command ID, so ties in longitudinal speed favor the larger lateral ID.
- Enumerated all 37 subsets of size zero through two per stream. Checked the common-subset and per-goal maxima against raw-record paths. Compact and recurrent states fall outside these subset bounds.
- Resampled the 48 whole setups with replacement 20,000 times using seed 191223. Each setup keeps all siblings and goals. Intervals condition on the chosen comparator and fixed fits. They do not correct for development selection or multiple comparisons. GRU results use the mean of three separately scored seeds at the primary tolerance. The six sensitivity rows omit the GRU. These checks cover the logged controls, without claiming a complete E3 screen.

All 868,320 logged actions and their stored final states matched. Replaying the original recurrent training code on independently reconstructed inputs reproduced every state and action for seeds 17, 29 and 43 on both primary sensors. The subset checks covered 1,918,080 goal outcomes. All 232 reported vectors of setup scores, means and paired intervals agreed within 2.3 × 10⁻¹⁶. No new physics was simulated.

To reproduce from the repository root with the original local Fetch environment, run

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 /private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetchpush_controls_check.py --refit
```
