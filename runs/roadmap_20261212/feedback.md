# D · How often should memory decisions receive feedback?

**Development study, December 12.** The historical AI2-THOR experiments compared terminal with mixed feedback. Changing the weights also changed which clocks supplied a signal. This experiment separates the two effects.

## Findings

**Eliminating query-sampling noise did not produce a clear restoration gain.** The all-clock mixed policy and the one-draw mixed policy had nearly identical mean success. The intervals cover zero in both tasks. A single mixed draw still provides credit to every prior drop affecting that query.

| Comparison, percentage points [paired 95% interval] | Cabinets | Switches |
|---|---:|---:|
| Exact mixed − one mixed draw | +0.09 [−1.02, +1.62] | 0.00 [0.00, 0.00] |
| Uniform − terminal | +1.85 [−1.11, +5.65] | −0.19 [−0.56, 0.00] |
| Event − terminal | +1.25 [−0.28, +2.45] | 0.00 [0.00, 0.00] |
| Mixed − terminal | +0.60 [−1.81, +2.92] | 0.00 [0.00, 0.00] |

At the final shared checkpoint on switches, one-draw gradient variance from query sampling was 0.0000729 versus a squared full-gradient norm of 0.00000872. Even here, averaging away that noise left greedy success unchanged. The one-draw policy achieved slightly lower final Brier loss than the all-clock policy, by 0.00163 [0.00001, 0.00444]. This is a secondary comparison on five kitchens.

On cabinets the stochastic development mixed Brier rose from 0.27316 at initialization to 0.28522 at epoch 30 under exact mixed training. On switches it fell from 0.25538 to 0.25013. More feedback cannot by itself explain the difference across tasks. The experiment uses the same full selector graph in every arm, so it cannot establish a wall-time speedup from sampling.

Torch jobs 26431182 (three tests), 26431342 (six workers, 42 fits), and 26431536 (paired report) completed. All 12 historical terminal and mixed controls reproduced with zero discrepancy. [Full comparisons, curves and variance](../room_feedback_density_20261212/summary.md) · [Per-seed results](../room_feedback_density_20261212/summary.json) · [Training code](../../scripts/train_scorer/room_feedback_density.py) · [Checks](../../tests/pusht/test_room_feedback_density.py) · [Launcher](../../torch/room_feedback_density.sbatch)

## Protocol fixed before fitting

Use the archived frozen RGB world model, two historical slots and four recent frames on cabinets and switches. Fit on kitchens 1–16. Evaluate 720 restoration requests in kitchens 21–25 per task and seed. No calibration images, goal information in selector inputs, fresh confirmation rooms, or new simulator calls. Verify the world model hash, request identities, original forecast scores and physical transitions before interpreting results.

Start all selectors with the same fresh weights within seed (17, 29, 43), with matched architecture, trajectory order, 30 epochs, 360 AdamW updates, learning rate 0.001, weight decay 0.0001, gradient clipping at one and batches of 64 histories. Use the final model greedily. Every training loss differentiates through the selector's own earlier deletion probabilities using the full two-slot dynamic program. No supervision is added by a warm start.

| D1 objective | Weight over clocks 6 through 14 |
|---|---|
| Terminal / deployment | The one actual restoration request at 14 gets all weight |
| Uniform | 1/9 each |
| Mixed | 1/2 at 14 and 1/16 at each of the eight earlier clocks |
| Event | 1/2 on the first transit view after the environmental shuffle at 10 and 1/2 on restoration at 14 |

Deployment coincides with terminal in this replay, so they share one fit. The event rule uses the prescribed schedule only in training. D1 compares every alternative with terminal using all positive-weight queries.

D2 holds the mixed target fixed. For each history in every update draw 1, 4, or 16 query times independently with replacement using the mixed weights as the proposal. Coupled draws share prefixes across arms. Average the selected losses including repeats, so each importance ratio is one. Compare to evaluating the exact mixed expectation over all nine clocks. All arms share the table, selector graph, data order and number of updates. Repeated draws do not create extra evidence. Density affects the number of queried prices, while evaluating the full graph keeps selector MACs fixed.

The primary D2 comparison is all clocks minus one draw for paired greedy restoration success. The D1 reference is terminal. Report Brier loss at the final and earlier queries, requested-view retention, stochastic-policy learning curves, time, compute, query counts, and individual seed outcomes. Average seeds and requests within each room, then enumerate all 3,125 paired room-bootstrap resamples. Intervals are 95% percentile intervals, conditional on these seeds, unadjusted and exploratory. A success interval touching zero is inconclusive. Better performance requires improved success, even when gradient noise falls.

Measure conditional gradient variance at identical mixed-policy checkpoints (epochs 0, 10 and 30) on one fixed, balanced training batch. For history i and clock t let g_it be the gradient of expected Brier under the selector's own continuation and g_i its weighted mean. For independent draws the trace of the query-sampling covariance of the minibatch gradient is

\[
\frac{1}{64^2 K}\sum_i\sum_t w_t\|g_{it}-g_i\|^2.
\]

Compute it directly and check sampled gradients against the exact gradient. This excludes trajectory sampling, training-seed variation and optimizer noise. Exact integration removes only the query-sampling term. Compare convergence using the common stochastic mixed Brier on development histories at fixed checkpoints, with no checkpoint selection.
