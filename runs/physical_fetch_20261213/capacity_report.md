# FetchSlide Load · one to eight retained probes

The best projection lead among the four budgets was 4.34 percentage points at K = 1. Every budget missed the 10-point development criterion. Larger memories helped the simple rules catch up. The strongest rule at K = 4 nearly matched the full history.

[Protocol](capacity.md) · [Paired measurements and action logs](capacity.json)

## Task success by memory budget

Same 48 development families, eight calibration probes, two sensor channels, 15 late goals and frozen world model throughout. Each retained record costs one byte, including its speed. Success is a percentage. The best fixed rule excludes gain scoring.

| Bytes | Best fixed | Individual gain | Goal coverage | Value | Projection | Full |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51.30 | 51.71 | 51.70 | 52.78 | 56.05 | 67.84 |
| 2 | 56.70 | 59.06 | 62.04 | 60.73 | 65.49 | 67.84 |
| 4 | 63.98 | 65.77 | 66.65 | 65.02 | 67.98 | 67.84 |
| 8 | 67.84 | 67.84 | 67.84 | 67.84 | 67.84 | 67.84 |

The recent-only score was 26.31%. The central-speed rule was the strongest fixed rule at K = 1, 2 and 4. At K = 8 all rules kept every probe. At K = 1 individual gain and goal coverage differ only in how they break ties.

## Can retention alone clear the simple controls?

Lead is projection success minus the best included rule. The two ceiling columns show the same difference for a privileged choice shared across all goals of each profile. They bound the frozen planner with subsets of recorded probes. All differences are percentage points with paired 95% intervals across whole families.

| Bytes | Best rule | Projection lead | Exact K ceiling lead | Up to K ceiling lead |
|---:|---|---:|---:|---:|
| 1 | Individual gain | 4.34 [2.98, 5.77] | 13.13 [11.81, 14.49] | 13.50 [12.18, 14.88] |
| 2 | Goal coverage | 3.46 [2.19, 4.75] | 11.71 [10.68, 12.73] | 11.88 [10.83, 12.90] |
| 4 | Goal coverage | 1.33 [0.51, 2.13] | 9.32 [8.41, 10.25] | 9.97 [9.00, 10.97] |
| 8 | All tied | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 9.07 [8.10, 10.15] |

Even with access to realized outcomes, no shared subset at K = 4 or 8 clears 10 points on these development families. At K = 4 the up-to-K ceiling misses by only 0.03 points. This is a statement about the re-used sample. At K = 1 or 2 there is mathematical room, but the privileged calculation can exploit unobservable outcomes and recover discarded evidence. Its score may be unattainable by a causal policy.

## Recovery and evaluation cost

Recovery is the fraction of the full-history gain over recent-only retained by projection. The margin is projection success minus the 70% recovery threshold in percentage points. Calls count world-model evaluations per profile, including the final decision. Unbatched call counts and measured batched time answer different compute questions.

| Bytes | Recovery | Recovery margin | Projection calls | Value calls | Rule calls |
|---:|---:|---:|---:|---:|---:|
| 1 | 71.6% | 0.67 [-1.20, 2.51] | 22 | 15 | 1 |
| 2 | 94.4% | 10.11 [8.80, 11.45] | 25 | 19 | 1 |
| 4 | 100.3% | 12.60 [11.49, 13.72] | 25 | 21 | 1 |
| 8 | 100.0% | 12.46 [11.45, 13.48] | 1 | 1 | 1 |

The K = 2 replay reproduced 90,720 action choices from 14 controllers, all their stored memories, and 21 paired metrics from the original screen. A second implementation reproduced projection actions and memory. All K = 8 actions matched full history exactly. The JSON includes measured inference times and action logs.

This is a budget diagnostic. Recurrent, system-identification and reactive controls were outside this sweep. No task qualifies from it. Intervals use 20,000 draws at seed 191223 and hold the selected rule fixed.

Reproduce from the repository root with the local NumPy environment.

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
/private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetch_capacity.py
```
