# One eviction policy across four tasks

The primary method is a neural policy trained from random initialization by sampled on-policy memory decisions over offline records. We score only the histories visited at weighted queries. No teacher, dense memory labels, task-specific value table, exact solver or policy-dependent physical rollout enters the training rule. The frozen world model and persistent history budget are fixed before fitting. This is a new comparison on previously inspected splits, not a fresh confirmation.

## Common training and inference

- Use the same item encoder and pooled scorer with 128 hidden units, SiLU, a public log clock and log age, mean pooling and the same architecture for every task. Only the feature input size varies. Fit separate weights on each dataset. The network has no persistent hidden state.
- Fill B=2 slots, then choose one of three deletions at each overflow. Sample K=16 independent paths per episode from the current softmax, temperature one. Sum each path's weighted losses from the deletion through the last query. Subtract the mean return of the other 15 paths on that episode. Descend the log probability times this detached cost difference. Share identical deterministic requests within a batch and preserve path multiplicity in the gradient.
- Use AdamW, learning rate 0.001, weight decay 0.0001, gradient norm cap 1, batches of at most 64 episodes grouped by decision count, 30 epochs. Shuffle within lengths and across batches. Use the last epoch. Use selector seeds 113,127,149 paired with model or run indices 17,29,43. No seed or checkpoint selection on evaluation data.
- At evaluation delete the item with highest logit, oldest in ties. Use one path, with no access to future observations. Separately report stochastic risk. Count training decisions, memory-conditioned queries before and after sharing, runtime and peak allocated accelerator memory. These counts exclude data preparation, fixed feature extraction, world-model fitting and physical outcome collection. The count of chosen memories is not a measure of throughput.
- Group evaluation by independent scenes, families or physical fixtures. Average sibling scores and the three fits within unit before a paired bootstrap with 20,000 draws, RNG 190920. Report 95% pointwise intervals conditional on the seeds. Never pool metrics across tasks. Preserve failed and negative results. A gain requires the interval to favor the selector. Treat an interval spanning zero as inconclusive.

## Environment inputs and losses

| Task | Frozen evaluation | Scores |
|---|---|---|
| Cued turn | Original projected perceptual model, four recent observations, final query | Forecast loss, route accuracy and cue survival, by length |
| Motion after occlusion | Three frozen forecasts, train pairs 0–511, check2 pairs 1312–1823 | Terminal mean +3/+6 position MSE and cue pair retention |
| PushT | Clean and distractor videos, frozen models trained at every query, four recent observations | Mean +6/+12 feature MSE, half the weight on the final query and half on the mean of earlier queries |
| Modified FetchSlide | Original 48 training setups and 64 held-out setups, 16 probes, two bytes, fixed planner | Failure of the chosen load, reported as success. Subtracting the best achievable failure cancels exactly in the leave-one-out advantage. |

No training cost may query unvisited survivor sets. A simulator's recorded potential outcomes for physical commands differ from a table of losses over memory states. Charge their acquisition separately. Predicting all 64 commands for a visited FetchSlide memory is part of the frozen planner.

## Comparisons

Retain the original full-history, recent-only, learned, exact and table results under their actual names. Compare on identical data and frozen predictions where matched. Local soft-label supervision, exact differentiation and fitted values are controls. Previously cached sampled gradients verify estimation only. For delay and computational scaling, report the earlier sparse PushT experiment separately because its world model differs. The ordinary four-task comparison does not by itself demonstrate successful long-delay learning or closed-loop physical control.
