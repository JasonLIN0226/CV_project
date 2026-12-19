# PushT B2b · Separate starting policy from feedback

[Project design, B2b](../../docs/context-retention-for-pretrained-world-models.md#b2b-does-the-rl-advantage-follow-the-feedback-schedule-or-the-starting-selector) · [B2a controls](../optimization_continue_20261212/protocol.md)

## Design

Each of the two supervised B0 starts, final-only and mixed, feeds four continuations. Continue supervised cross-entropy (CE) and run exact dynamic programming (DP) under each of the two feedback schedules. Include unchanged B0 for each start. Final-only gives all the weight to the final query. Mixed gives half there and divides half across all earlier queries. Code and receipts use `terminal` and `dense`, respectively. Each query averages +6 and +12 prediction errors.

Keep the previously trained history-capable world model frozen. Use the same preprocessing, available actions, observations, four recent frames, two memory slots, width-256 selector, logged training episodes (2,880), and cached forecast costs. The policy cannot see the marker annotation. This is a development comparison on marker-based PushT. It tests forecast quality. Generalization and task success require separate evidence.

* Within each start verify the archived tensor hash and the frozen world model hash. For CE, reproduce the first two rounds that generated the final accumulated training pools. Verify the combined original pool and label bytes against the archived B2a replay, which checked all three training rounds. Reuse the matching CE continuation. Relabel those exact pools under the other schedule using fixed survivors, within-pool cost standardization and softmax. Verify identical pool hashes, distinct target hashes and identical greedy B0 predictions. Advance the seeded shuffle through 30 passes, then use the same minibatch sequence for both objectives.
* DP computes the expectation over all reachable memories and all subsequent decisions of the current stochastic selector. Train with temperature one, 30 epochs, 64 episodes per batch, 1,350 updates, norm clipping at one. Shuffle with the selector seed plus 1,000 times the zero-based epoch. Use the same DP hardware and implementation across the four cells within a comparison. Check the starting weights and the final forward occupancy evaluation against the backward risk.
* Start both training rules with fresh AdamW at 0.001 and weight decay 0.0001. Match the additional selector linear multiply–accumulates, counting forward and backward and shared DP projections. Match to the nearest CE pool using B2a's 1,024-pool batches with the last one truncated and no clipping. Report update counts and timing separately. Freeze the last checkpoint and score on CPU. No tuning on the evaluation families.

## Estimands

Use greedy final MSE as the primary endpoint. For a start s and feedback o define the gain G(s,o) = CE(s,o) − DP(s,o). Positive values favor DP. Also report unchanged B0 minus each continuation. These comparisons distinguish DP improving from CE deteriorating.

1. Within each starting checkpoint compute G(s,mixed) − G(s,final). Average the two effects equally.
2. Within each objective compute G(mixed,o) − G(final,o). Average the two effects equally.
3. Subtract the feedback effect at the final-only start from the one at the mixed start. This interaction measures how much the two factors depend on each other.

Compare early, final and combined MSE for evidence of a timing trade-off. Report cue retention and stochastic final prediction error at temperature one as diagnostics. A starting-policy effect can reflect available headroom, learned preferences and different original CE pools. The DP versus CE contrast includes changes in continuation, optimization and state coverage. None of the contrasts alone identifies a unique mechanism.

## Pairing

Analyze v5b (clean) and v5c (distractors) separately. Within a rendering, keep the same seed pairs, development families and siblings across the whole grid. Use frozen world model seeds 17, 29 and 43 crossed with selector seeds 17, 29 and 43. The first stage covers world model 17, the interim stage adds 29 and the complete stage adds 43. Average seeds and the three siblings within each of 32 families. Use 20,000 paired percentile bootstrap draws with seed 20261212. Intervals are conditional on the fitted seeds and unadjusted for multiple comparisons. Leave confirmation families untouched.

One archived final-only start on v5c, world model 29 and selector 17, failed exact replay in B2a. Exclude this pair across all cells on v5c for the primary analysis. In a separate sensitivity analysis use its rebuilt B0, saved training pools and matched continued CE from B2a for the final-only start. Preserve its original mixed start. Keep all other pairs unchanged.

## Torch execution

Use `torch/optimization_pusht_crossover.sbatch` from the synchronized project root. In the arrays, set \(i=6w+3v+a\). Indices w and a enumerate world model and selector seeds 17, 29 and 43. Index v enumerates v5b and v5c. CE uses i for a final-only start and i + 18 for a mixed start. Job 34 uses two threads, and the other CE runs use six. A failed replay requires an exact digest match on a new attempt.

Run all four DP fits for one seed pair and rendering in the same H200 allocation. This repeats the two B2a diagonal cells on the same hardware as their crossed counterparts. Keep the original L40S outcomes separate. Verify the archived B0 hash on load. During CPU scoring compare every tensor of the epoch-zero checkpoint against the corresponding B0. The scorer receives all four checkpoints for that seed pair and uses the original B0 thread count. Store checkpoints outside the code tree, under the study name in the project's reproduction directory.

```bash
script=torch/optimization_pusht_crossover.sbatch
sbatch --partition=cs -c 2 --mem=6G --time=00:06:00 "$script" check
ce=$(sbatch --parsable --partition=cs --array=0-35 "$script" ce)
dp=$(sbatch --parsable --constraint=h200 --gres=gpu:1 -c 4 --mem=24G --time=00:23:00 --array=0-17%8 "$script" gpu)
score=$(sbatch --parsable --partition=cs -c 6 --mem=16G --array=0-17 --dependency=aftercorr:$dp "$script" score)
sbatch --partition=cs -c 2 --mem=6G --dependency=afterok:$ce:$score "$script" report --stage cross --variant both --omit-rebuilt
sbatch --partition=cs -c 2 --mem=6G --dependency=afterok:$ce:$score "$script" report --stage cross --variant both
```

Use the same project allocation settings as earlier PushT CPU and H200 jobs. For a retried CE index, use the successful replacement job in the dependency or wait for all attempts before reporting. The report requires a verified receipt for each cell. The optional `--ce-only` report compares the two supervised continuations on the fixed pools and has no DP estimate.

## Repeatability check added after the interim results

The earlier two-world-model clean mixed-start result changed direction in the crossover. Run `sbatch --partition=cs -c 2 --mem=6G "$script" repeat` after the first two world models have complete B2b results. This diagnostic compares the four original B2a contrasts with their exact seed-matched repeats, using the original exclusion only for the final-only distractor comparison. Check the frozen model, B0 and CE hashes, DP metadata, initial greedy predictions, and CPU rescoring differences. The primary crossover estimands, inclusion rules and checkpoints stay fixed.
