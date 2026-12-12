# PushT with exact sequential credit

**TL;DR** Per-step training lowered earlier forecast error but discarded every cue by the final query. Final-only training kept the cue reliably on clean PushT and failed in two of three distractor runs. Exact expectation includes rare successes, but a policy that usually deletes a cue later gets very little credit for saving it now.

[Protocol and objective](protocol.md) · [Paired estimates and seed results](summary.json) · [Training code](../../scripts/train_scorer/pusht_exact_dp.py) · [Previous comparison](../pusht_feedback_20261211/README.md)

## Matched comparison

Each selector controlled its own later deletions. We differentiated through every reachable two-frame memory at every decision. Both arms used the same initialization within seed, minibatches, 30 epochs, causal scorer, frozen reader, four recent frames and two archive slots. Final-only assigned all weight to the query. Per-step assigned half to the query and split the rest equally across earlier forecasts. Every error below is mean standardized visual-feature MSE at +6 and +12. Lower is better.

| Validation variant | Greedy deployment | Earlier MSE | Final MSE | 50/50 MSE | Kept a cue | Identified sibling |
|---|---|---:|---:|---:|---:|---:|
| Clean | Final only | 0.921 | 0.417 | 0.669 | 100% | 79.3% |
| Clean | Per step | 0.753 | 0.622 | 0.687 | 0% | 33.3% |
| Distractors | Final only | 1.046 | 0.509 | 0.777 | 33.3% | 48.3% |
| Distractors | Per step | 0.999 | 0.569 | 0.784 | 0% | 33.3% |

| Per step minus final only | Earlier MSE, 95% interval | Final MSE, 95% interval | 50/50 MSE, 95% interval |
|---|---:|---:|---:|
| Clean | −0.168 [−0.197, −0.136] | +0.205 [+0.158, +0.252] | +0.018 [−0.010, +0.046] |
| Distractors | −0.047 [−0.058, −0.035] | +0.061 [+0.045, +0.077] | +0.007 [−0.002, +0.015] |

Both intervals for the 50/50 difference include zero. The earlier improvements did not establish a benefit on the per-step objective itself. We used 20,000 paired family bootstrap draws on the same 32 validation families per variant, averaging over three siblings and three fixed seeds first. These intervals describe family variation conditional on those seeds. This is exploratory reuse of validation data.

## Where the final credit goes

The earlier [reader diagnostic](../pusht_feedback_20261211/README.md) found that the query-trained reader could increase earlier forecast error when given the right cue. In the first validation family, the three recorded videos differ at frames 8–10 and then agree until frame 56. The first decision about the cue is at frame 12. Neither immediate target at 18 or 24 distinguishes the siblings. The final query at 52 has distinguishing targets at 58 and 64.

We also measured how future deletions affect the value of keeping the last cue. For every training episode we presented the same type of pool, frames 0 and 1 plus the last cue frame. We compared keeping the cue in place of either old frame with dropping the cue. We then repeated the calculation with future deletions of that cue forbidden. All other future decisions still used the learned policy. This intervention uses annotations only for diagnosis.

| Per-step selector, mean over seeds | Later decisions | Final MSE reduction | Earlier MSE cost | 50/50 MSE reduction |
|---|---|---:|---:|---:|
| Clean | Own policy | <0.0001 | 0.0071 | −0.0035 |
| Clean | Protect cue | 0.3727 | 0.2320 | +0.0704 |
| Distractors | Own policy | <0.0001 | 0.0033 | −0.0016 |
| Distractors | Protect cue | 0.3304 | 0.1179 | +0.1063 |

Keeping the cue once helped very little under the learned per-step continuation. Keeping it through the query helped enough to outweigh the earlier penalty on average. This shows why an isolated correct decision can receive weak credit even with exact DP. These are conditional training-set comparisons for a standardized pool. They do not establish the cause of convergence or measure a deployable improvement.

## Seed sensitivity and deployment

| Variant | Seed | Final-only MSE, greedy | Final-only MSE, stochastic | Per-step MSE, greedy | Final-only cue rate, greedy |
|---|---:|---:|---:|---:|---:|
| Clean | 17 | 0.4175 | 0.6219 | 0.6223 | 100% |
| Clean | 29 | 0.4176 | 0.4175 | 0.6196 | 100% |
| Clean | 43 | 0.4154 | 0.4158 | 0.6227 | 100% |
| Distractors | 17 | 0.5723 | 0.5720 | 0.5723 | 0% |
| Distractors | 29 | 0.5672 | 0.5669 | 0.5674 | 0% |
| Distractors | 43 | 0.3863 | 0.3860 | 0.5683 | 100% |

Stochastic scores integrate all paths under the trained softmax. Greedy scores follow the maximum deletion logit. In the [clean seed 17 replay data](v5b/seed_17/dp_cue_credit.json), the final-only deletion probabilities at frame 12 of the second episode were about 0.3337, 0.3336 and 0.3327. Greedy selection retained the cue. The final-only policy's mean stochastic cue survival over the training set was about 0.0000002. A slight preference can determine every greedy decision while having almost no effect on long-run survival under sampling.

In the distractor condition the mean difference is driven by seed 43. The other two seeds had essentially equal final MSE between arms. Seeds vary both the frozen reader and the selector initialization. Seed 17 used an L40S with PyTorch 2.5.1, and seeds 29 and 43 used RTX 6000 hardware with PyTorch 2.9.1. Arms within each pair ran together. Between-seed differences cannot be ascribed to initialization alone.

## Earlier training recipes

| Training recipe | Clean final only | Clean per step | Distractors final only | Distractors per step |
|---|---:|---:|---:|---:|
| Previous fixed survivors | 0.417 | 0.532 | 0.380 | 0.429 |
| One improvement, sampled decisions | 0.416 | 0.595 | 0.383 | 0.545 |
| One improvement, all decisions | 0.417 | 0.591 | 0.391 | 0.533 |
| Exact current-policy DP, all reachable states | 0.417 | 0.622 | 0.509 | 0.569 |

The one-improvement controls fit labels computed under the released selector. The original fixed-survivor recipe was retained in the earlier study to isolate feedback timing. The new direct optimization also changes the loss, starting policy and distribution of training states. Only the two arms within a row isolate feedback timing. Exact DP did not improve the previous final-query result.

## Verification and scope

- Per seed, variant and epoch, 2,880 training episodes cover 138,393 decision times, 56,916,804 reachable time-and-pair states and 170,750,412 action values. Paths that lead to the same pair and time share a continuation. The same 60,455,316 distinct pair forecasts serve both objectives.
- Every greedy validation decision was checked against the frozen reader. The maximum discrepancy across those checks and direct final decoding was below 0.000003. Short exhaustive tests matched both losses and parameter gradients, and a GPU test checked changing batches and parameters under graph replay.
- Rebuild the tables in this report with `python -m scripts.aggregate_results.pusht_exact_dp`. The [replay renderer](../../scripts/visualize/pusht_memory.py) uses observations exported from the private dataset via the trace stage. The public code snapshot excludes raw RGB, checkpoints and videos.
- The [decision objective](protocol.md#what-a-successful-push-would-require) is to choose a push with high probability of success. Logged MSE alone cannot score alternative pushes. A direct test would reset identical simulator states, try the same candidate pushes and measure how much success is lost by selecting with compressed history.
