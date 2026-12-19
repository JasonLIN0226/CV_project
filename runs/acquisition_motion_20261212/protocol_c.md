# Motion C development protocol

## Scope

Only the anonymous Episode A training tensors and its final model weights are available to this fit. Scene pairs 0–383 remain the reader fit, 384–511 the selector fit, 512–607 the reused development split. No physical action changes and no new family draws. All conclusions concern the selected memory distribution on a fixed stream. No access to registered validation or confirmation. If A exposes a data or software fault, stop here and resolve it before fitting.

## Frozen design

Use the same three readers and their three crossed selector initializations as Motion A. For each combination load the exact same recent predictor, initial residual adapter and initial selector. Never update the recent predictor in C0, C1 or C2. Never update the initial unadapted reference. Use a single frozen A4 reference and four additional controls.

| Comparison | Adapter updates | Selector updates |
|---|---|---|
| A4 reference | None | None |
| C0 selector alone | None | 3 rounds × 10 exact terminal-risk epochs |
| C1 fixed contexts | 3 rounds × 5 epochs with fixed behavior | Same as C0 |
| C2 selector contexts | 3 rounds × 5 epochs with the current greedy selector | Same as C0 |
| C2-reader | Same schedule as C2 with the original fixed selector | None |

For C1, each episode follows one sample from an equal mixture of FIFO, uniform reservoir, coverage or visual change at its sampled query, independently per query. C2 uses an irreversible trajectory of its current greedy selector. Both conditions provide exactly two valid slots wherever the clock permits, with no dropout at this stage. For every adapter update match recent context, actions, observed targets, batch order, optimization and clock sampling across these arms. Each episode provides the terminal forecast and one uniformly drawn earlier valid forecast each epoch. Batch 64, AdamW at 0.0001, weight decay 0.01, gradient clipping 1, reset the optimizer at round boundaries. Generate selector histories before each round and freeze these while updating the adapter.

After each reader update freeze the adapter, regenerate terminal costs for every legal pair, then update the selector using full stochastic exact DP for all eligible decisions. Use AdamW at 0.0002 with weight decay 0.01, gradient clipping 1 and batch 64. Pair initial parameters and minibatches across C0–C2. Use the last epoch of each round. C0 reuses the same fixed cost table. Reader-only adaptation does not use a selector cost table. Additional joint tuning changes the comparison and is outside this frozen initial C0–C2 contrast.

## Evaluation and failure criteria

Apply each reader to identical empty, FIFO, random, frozen A4 and diagnostic cue inputs first. For the diagnostic similar but incorrect memory, use the opposite sibling's content at the same cue times. This sibling has matching scene and action context. Then score the greedy selector native to that fit. Evaluate the same early clocks across methods and terminal +3/+6 queries using raw I-JEPA MSE. Report decoded position as a post hoc diagnostic. In every round score the native system and frozen A4 inputs. Distinguish the benefit of keeping a matched input from that of changing the selector.

The primary joint criterion at round three is reduced early penalty without a material terminal loss increase on common frozen A4 inputs. Early penalty is the mean over clocks 5 through query minus one of the memory-conditioned forecast loss minus that reader's masked loss, averaged within episode. For the terminal comparison, a loss above 1.01 times C1 is material. Require paired upper 95% bounds below zero for C2 minus C1 on the early penalty and C2 minus 1.01 times C1 on final risk. Report the same contrasts for native selectors and C2 versus C0. If C1 and C2 both improve over C0 without detectable separation, the result supports additional training only. If losses are too uncertain to rank the methods, record an inconclusive interval. Compare informative and masked memory on history-relevant terminal forecasts. On Motion A's earlier low-history subset compare the learned and empty inputs and the most recent two observed frames of the same segment outside the recent window when available. State when no such legal pair exists.

Average over siblings and the fixed nine seed combinations then resample development families jointly 20,000 times with paired percentile intervals. Report per-reader and per-selector means, runtimes, update counts and reader evaluations separately. A conditional interval describes only these particular seeds.
