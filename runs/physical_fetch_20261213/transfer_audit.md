# FetchSlide transfer audit

**The recorded conclusions reproduce.** The projected pair leads the strongest reported control by 3.07 percentage points on new in-range surfaces, 2.46 on smooth ones and −2.77 on rough ones. All fall below the ten-point requirement. One numerical near-tie changed a command in a separate baseline with zero effect on success or the conclusions.

| Development sample | Projected pair | Best reported control | Paired difference, pp [95%] |
|---|---:|---:|---:|
| Original load data | 65.49% | Goal coverage 62.04% | +3.46 [2.19, 4.75] |
| New in-range | 67.64% | GRU 64.57% | +3.07 [1.69, 4.51] |
| Smooth middle zone | 57.16% | GRU 54.70% | +2.46 [0.55, 4.40] |
| Rough middle zone | 33.63% | GRU 36.39% | −2.77 [−4.63, −0.83] |

Use the saved `over_control` comparison for the strongest reported control. The `project_lead` field excludes the GRU. The three new views share 48 matched families. The original load data have separate seeds. Intervals describe development comparisons with 20,000 whole-family resamples and seed 191223. No confirmation cases were used.

## Checks

- Recomputed all 414,720 goal outcomes across the four samples from the stored trajectories, including table exits and falls. Starting from fresh simulator resets, sampled one sibling and command per new family with seed 20261213, excluding the launch already repeated during bank creation. Repeated each draw in all three views. **All 144 trajectories reproduced exactly.**
- Recomputed every policy action using the frozen procedures. Scored each saved decision by direct indexing. Refit GRUs for seeds 17, 29 and 43 with 60 epochs each. All states and actions of all three GRUs matched exactly. Of 492,480 policy actions across all methods, 492,479 matched exactly and every success indicator matched.
- The projected belief filter reproduced every address and decision in NumPy 1.26.4. An independent implementation checked all 164,610,048 affinities at each of two precision settings. All were finite. Float32 roundoff reached 1.0000012 for a similarity bounded by 1 in exact arithmetic. Repeating in float64 changed zero addresses and zero actions. No numerical warnings arose in this run. This checks the observed consequences of the earlier warnings without identifying the source of those warnings.
- Rebuilt all 184 within-sample intervals and 18 paired transfer intervals. The maximum absolute discrepancy across the checked means, family values and interval endpoints was below 6 × 10⁻¹⁷.

## One low-severity discrepancy

The original full-history forecast on rough fixture 24137, sibling 2, goal 4 selected command 8 in the archive and 10 on replay. Their recomputed probabilities differ by one float64 unit. A separate calculation at 100 decimal digits gives a probability advantage of about 6.09 × 10⁻¹⁷ to command 10. Two additional physical replays reproduced the respective traces exactly. Both ended within the 50 mm tolerance, at 39.57 mm and 18.22 mm. No measured success, comparison or qualification decision changes. The projected pair, belief filter and GRU actions were unaffected.

## Reproduction

The [audit script](../../scripts/aggregate_results/physical_fetch_transfer_audit.py) used the local Fetch environment with NumPy 1.26.4, MuJoCo 3.3.7 and the base interpreter's PyTorch 2.7.1. The [audit receipt](transfer_audit.json) records hashes, trial IDs, versions and numerical checks. The [original results](transfer_results.json), [bank manifest](transfer_banks.json) and [protocol](transfer.md) remain unchanged.
