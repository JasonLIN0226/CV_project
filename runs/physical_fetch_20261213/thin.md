# Can fixed time samples replace two complete calibration trials?

This [E3 development control](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) follows the [joint collision diagnostic](impact_probes.md) and its [precision check](impact_probes_sensitivity_report.md). Retain the same 96 training and 48 development fixtures, first eight calibration trials, 16 joint commands, five uniformly weighted goals revealed at the end, stationary geometry and single-puck measurement channels. The times below were chosen after the previous exploration of these families. This is an exploratory control on reused development data.

## Persistent memory

Every incoming calibration exposes 26 forward displacements of the active puck and 26 of the gripper. Store one unsigned byte identifying the puck and the speed, plus selected numeric displacements. In each trial take the gripper at ticks 3 through 10 inclusive and the puck at ticks 5, 10, 16 and 26. These times are fixed across profiles, orders and goals. Pack the eight records in arrival order without padding. Use the common probe clock to index the write. No per-stream clock, mask, fixture-specific parameter, latent estimate or goal persists outside the records. Assemble masks and estimate the two profiles only after the final write, using only the bytes. The original visible fixture is presented to the outcome model at decision time.

| Representation | Per value | Two complete records | Eight sparse records | Eight complete records |
|---|---:|---:|---:|---:|
| Simulator precision | 8 bytes | 834 | 776 | 3,336 |
| Float32 | 4 bytes | 418 | 392 | 1,672 |
| 0.1 mm or 1 mm signed integer | 2 bytes | 210 | 200 | 840 |

Quantize relative displacements before feature construction. Round integers to nearest with ties to even. Reject overflow. Compare methods within each format. Check each byte count from the packed buffer. Budgets include every address. Shared model parameters and time-invariant sampling rules are separate. The original one-byte token study had a different observation and budget.

## Fixed prediction and scoring

Reproduce the frozen Extra Trees outcome model from training labels and verify its private forecast and recent reference against the earlier archive. For every arm train the single-puck inverse by the original procedure with the same masks, labels, objective, seeds and tree settings. The unbounded reference uses the original 26-tick motion feature extractor. Verify its simulator, 0.1 mm and 1 mm outputs against the earlier runs. The **primary bounded control** gives only the 12 stored measurements for each observed trial to the same masked inverse training routine. A sensitivity analysis reconstructs the 26-point trace by piecewise linear interpolation from the initial zero and recorded values, holding the gripper at its last recorded displacement afterward. Use the original feature extractor on that reconstruction, with either a separately calibrated inverse or the untouched full-history inverse. Every arm shares the same frozen map from estimated physics and current geometry to the 16 × 5 outcome table.

Report success, parameter errors, A minus B paired differences and inference costs. Compute the maximum possible advantage of any competing controller by subtracting this control's success from the factual best command for each profile and goal. Also report the true-parameter model's advantage separately. A factual ceiling lead below 10 percentage points on these families rules out the E3 margin against this control for the frozen command set. A larger lead is inconclusive. Use 20,000 paired resamples of the 48 whole fixtures at seed 191223. The intervals condition on fixed trained models. No selector training, new physics, threshold adjustment or promotion.
