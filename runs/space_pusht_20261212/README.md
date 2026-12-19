# SPACE on the original PushT reader

**Development comparison, December 12.** The [paper](https://arxiv.org/html/2609.32592v1#S3.SS2) already scores whole candidate memories against observed futures and includes delayed consequences. Our earlier [Motion ablation](../motion_v2_continuation_20261210/README.md) and [PushT B5](../optimization_pusht_20261212/objectives_all.md) change the continuation within a neural selector. This comparison runs the [released SPACE controller](https://github.com/GilliaN-HJ/SPACE/tree/5a073bcc303f006834bfb6ae0010c11747ded615/src/space) with a PushT interface. It is a benchmark adaptation.

## First-reader results

[Paired report](first.md) · [Underlying estimates](first.json)

Reader 17 across three selector seeds and 32 development families gave lower terminal MSE for warm-started DP than for the paper-continuation adaptation. The difference was −0.18550 [−0.22877, −0.13994] on clean data and −0.16684 [−0.20874, −0.12376] with distractors. The released-code continuation gave similar point estimates. These are paired development comparisons at fixed reader and two slots, with implementation differences listed below.

Two controls limit attribution. The previous supervised checkpoint B0 already had terminal MSE 0.42064 and 0.38629, close to B3's 0.42304 and 0.38329. SPACE overrode its reservoir fallback only 23 and 9 times in 13,716 decisions per rendering. Shortening the warmup alone produced zero overrides. The data support a difference between the tested systems, without establishing that exact DP, own-policy credit or one particular gate caused it. Thresholds were transferred from streaming video. Independent validation of tuning would be needed for a claim about the best achievable SPACE performance.

## Design fixed before scoring

On both clean v5b and distractor v5c use 2,880 training episodes and 96 development episodes in 32 physical families. Report reader 17 with all three selector seeds 17, 29, 43 first. Then cross all three reader seeds with all three selector seeds. Reserve confirmation families. Use the original two-slot frozen reader from experiment B with its original preprocessing and four recent observations. The historical reader had cue exposure in training. No controller receives cue timestamps, hidden physics or future images.

- **SPACE paper**, primary. Enumerate every drop. Measure immediate forecast error and mean error over 32 writes including this one, following reservoir sampling after the forced choice. At the nth eligible item, discard the arrival with probability 1 − 2/n and otherwise replace a uniformly chosen old item. Share subsequent draws across candidates.
- **SPACE code**, sensitivity. The [released rollout](https://github.com/GilliaN-HJ/SPACE/blob/5a073bcc303f006834bfb6ae0010c11747ded615/src/space/offline.py#L90-L105) draws uniformly over the three deletion indices at subsequent clocks. Keep the reservoir reference action and online fallback in both variants. All other settings stay fixed.
- **SPACE short**, sensitivity. Use the paper continuation with two warmup decisions instead of sixteen. This checks whether the default warmup precludes useful early interventions on short episodes. Report every arm irrespective of its performance.
- **Reservoir** uses the same pseudorandom fallback without any overrides.

Use the official slow-basis fit, standardized utility targets, uncertainty calculation and override controller. Keep the default thresholds, rank 32, lags 1 and 32, prototype smoothing, history window and 32 state and action neighbors. Fit the basis from per-horizon reservoir traces with equal episode weight. Sample one valid anchor uniformly per training trajectory with seed 20260813, and use the same anchor for FIFO and reservoir prefixes. No anchor can run past the terminal query. Train-time behavior seed is 0. Build two target arrays on one shared set of 5,760 bank states. Relative immediate and rollout costs receive equal weight after separate standardization. The batched retrieval routine is checked against the upstream routine.

The reader replaces the native JEPA. Its two +6 and +12 predicted change vectors and image embeddings are already 128-dimensional, so use an identity projection in the action features. Use the mean original standardized feature MSE over the two horizons in place of cosine loss. Cached training table lookups are charged separately. The frozen forecast uses the supplied 12-step command plan, so SPACE indirectly accesses that plan at each write. B's actor sees past commands only. Score outcomes after all memory paths are fixed. This comparison shares the readout and two historical slots, while allowing different additional state and write-time compute. Timing on different machines cannot establish a speedup.

## Estimands

Primary contrasts are warm-started fixed-temperature DP (B3) minus SPACE paper in terminal MSE and the equally weighted mean of terminal and earlier MSE. Match the DP training objective to each endpoint. SPACE uses the same path for both. Report B0, B1 and B4 as secondary comparisons. Pair on physical family, average all three siblings and fitted seeds within each family, and resample 32 families with replacement 20,000 times. Marginal 95% intervals are conditional on these seeds and have no multiplicity correction. A difference in forecast quality does not establish a difference in robot success.

The bank byte count includes normalized features, state index, relative costs and basis per controller. In addition to the two retained frame records, the controller maintains a 64-float prototype and two histories of at most 32 scalar distances plus counters. Report separate training and deployment call counts. The DP actor uses no forecast calls for a write. SPACE batches three candidate forecasts per write. This comparison does not vary only continuation policy.

## Reproduction

Use a local checkout of the [official repository](https://github.com/GilliaN-HJ/SPACE). Create a dependency archive on the local machine with the following commands from this project. The ignored archive travels through Mutagen. No third-party source is committed here.

```sh
mkdir -p build/space_dependencies
git -C "$SPACE_CHECKOUT" archive --format=zip --output="$PWD/build/space_dependencies/space-5a073bc.zip" 5a073bcc303f006834bfb6ae0010c11747ded615 src/space
```

Submit [the launcher](../../torch/space_pusht.sbatch) through Torch Slurm. Use `preflight`, then `test`, then `fit` for array elements 0–5. Even indices use clean data, odd indices use distractors. Consecutive pairs use readers 17, 29 and 43. The `first` report requires fits 0 and 1 and the first B reader results. The `all` report requires all six fits and the complete B grid.

[Reader interface](../../scripts/evaluate/space_pusht_inputs.py) · [Evaluation](../../scripts/evaluate/space_pusht.py) · [Tests](../../tests/pusht/test_space_pusht.py) · [Aggregation](../../scripts/aggregate_results/space_pusht.py) · [Preflight](preflight.json)

## Torch execution record

| Job | Purpose |
|---|---|
| 26414703 | All six readers passed all 864 sampled horizon checks against the archived tables. Maximum absolute discrepancy 9.54 × 10⁻⁷. Each training stream contains 45–51 full-memory decisions. |
| 26414745 | Six tests passed, including agreement with upstream reservoir draws, feature construction, two-stage retrieval and independent scalar rollouts. |
| 26414766 | Six reader and rendering combinations with up to two simultaneous CPU workers. Each fits the banks once, then evaluates three policy seeds. |
| 26414768 | First-reader report after array elements 0 and 1. |
| 26414769 | Full report after both the SPACE array and the B cross-reader report 26373662. |
