# Frozen LeWM pair diagnostic · execution and checks

[Report](README.md) · [Protocol](protocol.md) · [Original interface](../independent_lewm_20261212/interface.md) · [Matched checkpoint provenance](../lewm_rate_20261214/reproduction.md) · [Checksums](SHA256SUMS)

## Matched comparisons

All differences show the row's full-rate rule minus the comparator, in 10⁻⁶ projected MSE. Negative values favor the row's rule. Each interval uses the same 20,000 bootstrap draws over 32 development families. The A0 gap includes every effect of the fitted residual adapter. The masked comparator holds those weights fixed. Schedule minus mask is positive on average and uncertain.

| Rule | A0 | A-empty | Same adapter masked |
|---|---:|---:|---:|
| Training schedule | −20,035 [−25,122, −15,242] | −474 [−954, −8] | +167 [−58, +451] |
| Family hindsight | −20,479 [−25,579, −15,664] | −918 [−1,395, −458] | −277 [−454, −66] |
| Episode hindsight | −20,608 [−25,709, −15,789] | −1,047 [−1,529, −584] | −406 [−590, −191] |

| Rule | FIFO | Uniform reservoir | Complete archive |
|---|---:|---:|---:|
| Training schedule | −47 [−203, +113] | −67 [−168, +31] | +63 [−23, +147] |
| Family hindsight | −490 [−634, −367] | −511 [−613, −422] | −381 [−520, −255] |
| Episode hindsight | −619 [−788, −477] | −640 [−764, −534] | −510 [−644, −390] |

All three full-rate fits show the same direction of the family hindsight versus masked difference. The [evaluation receipt](evaluation.json) includes the full set of seed-level scores. The [paired data](paired.json) include both streams and both error components.

| Seed | Masked | Training schedule | Family hindsight | Episode hindsight | Family hindsight with early contents swapped |
|---|---:|---:|---:|---:|---:|
| 17 | 0.018168 | 0.018207 | 0.017851 | 0.017719 | 0.018132 |
| 29 | 0.018057 | 0.018143 | 0.017735 | 0.017579 | 0.018061 |
| 43 | 0.018344 | 0.018718 | 0.018151 | 0.018053 | 0.018349 |

The [earlier matched test](../lewm_rate_20261214/README.md) measured ordinary q−5 to q prediction using these frozen weights. The full archive scored 0.002813 and the masked model scored 0.002769, versus A0 at 0.005544. This follow-up searched pairs at q only. It does not establish performance on ordinary queries for the new schedule or either hindsight rule.

## Cost

The [parent preprocessing](../lewm_rate_20261214/reproduction.md) supplied 1,077 native and 4,071 intervening camera observations through q for the 96 development episodes. Each stream is charged for all 5,148. There were 96 separate q+5 target encodings. The cache holds 192 native forecasts, of which only the 96 terminal forecasts were used. The fixed schedule also reuses existing training features and targets. Additional image encoder, base predictor, teacher, policy network and simulator calls were all zero. All 271,008 parameters per adapter stayed frozen. The training schedule stores two constants per stream. No parameters were optimized.

At deployment, a two-slot rule keeps two 192-dimensional float32 projections with int64 timestamps, 1,552 bytes beyond the three native frames and 32 shared bytes of actuator state. The complete archives use 8–9 native records (6,208–6,984 bytes) or 48–54 full-rate records (37,248–41,904 bytes). Both hindsight searches use the offline cache, future outcomes and many model calls. Their selected inputs respect the slot budget, while their search procedures exceed the storage and information available to a live selector.

The call counts below are individual residual predictions across the three fitted seeds, independent of batching.

| Stage | Native | Full rate | Both streams or shared |
|---|---:|---:|---:|
| Fixed schedule calibration on 2,160 training records | 181,440 | 7,309,440 | 7,490,880 |
| All legal pairs on 96 development records | 8,568 | 362,313 | 370,881 |
| All records at once | 288 | 288 | 576 |
| Two alternate siblings for each of four pair rules | 2,304 | 2,304 | 4,608 |
| A-empty and masked | — | — | 576 |
| Warmup and timed pair reads | — | 165 | 165 |

The calibration evaluates 28 and 1,128 pairs, respectively, at positions common to every training episode. The evaluation can use all positions valid at each terminal query. Uniform, FIFO, fixed and both hindsight rules reuse the same table. Uniform couples the same pair across siblings for the component split. The early intervention averages over both cyclic donor permutations. Each permutation preserves the recipient's timestamps, target and action plan.

Median latency for a single selected pair at the first development episode was 0.1031, 0.1125 and 0.0996 ms respectively on four Torch CPU threads, using five warmups followed by 50 reads. This excludes image processing, base prediction, pair search and record preparation. The entire evaluation script after initialization took 2.09 s. Setup and environment activation are included in the Slurm elapsed times below.

| Slurm job | Purpose | Elapsed | State |
|---|---|---:|---|
| 26564203_0 | [Seed 17 schedule](schedule_17.json) | 24 s | Completed, exit 0 |
| 26564203_1 | [Seed 29 schedule](schedule_29.json) | 27 s | Completed, exit 0 |
| 26564203_2 | [Seed 43 schedule](schedule_43.json) | 23 s | Completed, exit 0 |
| 26564259 | [Frozen evaluation](eval_26564259.log) | 13 s | Completed, exit 0 |

## Reproduction

For a fresh reproduction, start in a clean project copy with the original LeWM and full-rate weights, receipts, feature caches and pinned dependencies. Include only the [protocol](protocol.md) in this new output directory before submitting. Jobs protect recorded outputs against overwriting. Use the project root on Torch and wait for the synced files to be present.

```bash
source torch/cluster.sh
out="$BM_REPO/runs/lewm_pairs_20261214"
fit=$(sbatch -A "$BM_ACCOUNT" --job-name=lewm-pairs-s --parsable --array=0-2%3 --cpus-per-task=4 --mem=8G --time=00:10:00 --output="$out/schedule_%A_%a.log" torch/lewm_pairs.sbatch calibrate)
sbatch -A "$BM_ACCOUNT" --job-name=lewm-pairs-e --dependency=afterok:$fit --cpus-per-task=4 --mem=8G --time=00:10:00 --output="$out/eval_%j.log" torch/lewm_pairs.sbatch evaluate
```

The [training-only evaluator](../../scripts/evaluate/lewm_pairs_schedule.py) uses the parent access guard. The [pair evaluator](../../scripts/evaluate/lewm_pairs.py) computes the [fixed schedule](fixed.json) before loading the development pack. The maximum difference from the parent controls across seeds and families was 6.04 × 10⁻⁹.

After the results sync to the local project copy, run the following checks and aggregations locally.

```bash
export PYTHONPATH="$PWD:$PWD/src"
python tests/pusht/test_lewm_pairs.py -v
python scripts/aggregate_results/lewm_pairs.py
python scripts/aggregate_results/lewm_pairs_plot.py
```

All four [synthetic tests](../../tests/pusht/test_lewm_pairs.py) passed. The [independent aggregation](../../scripts/aggregate_results/lewm_pairs.py) checked the schedule search, file hashes, exact write positions, all 370,881 valid pair entries, choices, selected losses, mean uniform error and original and swapped component splits from [saved arrays](pairs.npz). It then generated the paired intervals. The [plot](../../scripts/aggregate_results/lewm_pairs_plot.py) reads those intervals directly.
