# E4 probe bank audit

**All 144 sampled replays matched both channels at every tick.** The 96 training and 48 development resets exactly match their [coupled collision fixtures](collision_audit.md). Their seeds are disjoint. None of the 34,560 distinct physical probe trials used any of the 16 joint deployment amplitudes.

[Plan](length_audit_plan.md) · [Training audit](length_audit_train.json) · [Development audit](length_audit_dev.json) · [Script](../../scripts/aggregate_results/physical_fetch_length_audit.py)

| Prefix | Training exits / probes | Development exits / probes | Streams exposed across both splits | Resets observing one puck only, train / dev |
|---:|---:|---:|---:|---:|
| 5 | 0 / 1,440 | 0 / 720 | 0 | 6 / 1 |
| 10 | 0 / 2,880 | 0 / 1,440 | 0 | 0 / 0 |
| 20 | 0 / 5,760 | 0 / 2,880 | 0 | 0 / 0 |
| 40 | 0 / 11,520 | 0 / 5,760 | 0 | 0 / 0 |
| 80 | 0 / 23,040 | 0 / 11,520 | 0 | 0 / 0 |

Each prefix nests inside the same order. There are 864 training and 432 development streams at every length. Crossing three profiles per puck reuses each physical probe in three streams. Every schedule has 40 different amplitudes for each puck. Between 32 and 36 amplitudes recur across pucks within a reset, distinguished by their object tag. The first five trials sometimes omit one puck. By ten trials, both pucks appear in every reset.

The stored motion records contain longitudinal displacement only. Every center remained inside the table's longitudinal limits in the stored samples. The full bank reported no lateral or height violations. Independent checks of all 520 substeps on one randomly selected shot per reset confirmed those limits. Every replay involved positive impulse on the active puck, with no contact between pucks or robot contact on the parked puck. The center rule permits edge overhang. The smallest measured forward clearances were 4.40 mm during training and 0.74 mm on development, below a puck radius of 25 mm.

The 0.1 mm instrument fit signed 16-bit values without overflow. Each record costs 105 bytes, including the one-byte puck and amplitude tag. All 103,680 ordered addresses and profile assignments agreed with the independently reconstructed schedules. A synthetic check of the actual stream code matched per-object sums and counts to the full scan on all 6,480 stream prefixes. This checks the arithmetic and indexing, independently of policy accuracy.

```bash
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  /private/tmp/cvwm-fetch-env/bin/python -B scripts/aggregate_results/physical_fetch_length_audit.py all
```
