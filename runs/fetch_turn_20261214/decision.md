# Can a trained controller exploit the saved evidence?

**The same three-bit records support better pushes when we change the action model.** With a fitted response filter, the new model improves success from 62.49% to 64.01% on the 64-write streams. Even perfect action choice can now add only 9.08 points on these fixtures. This resolves the unrestricted ten-point question left open by the [original filter](compact.md). The task fails the E3 margin regardless of how memory is represented.

[Design](decision_model_plan.md) · [Commands, fits and scores](decision.json) · [Executed audit](decision_live.json) · [Capacity and oracle analysis](capacity.md) · [Source](../../scripts/aggregate_results/fetch_turn_decision.py)

## Same evidence, different action estimates

At each of eight stations the robot stores the same three-bit code as before. The late request and the option to correct at tick six are unchanged. Train a small model on the original 96 training fixtures. It predicts which first strokes admit a successful continuation and, after one is executed, which continuation succeeds given its measured displacement and yaw. The no-memory control receives the same inputs except for a zero code vector. The two decision heads have 13,032 parameters together. All three conditions use identical initialization, training order, architecture and 1,620 updates within each seed. No memory update was trained here.

| History | Previous decision model | New model | Paired change in points [95%] | New model minus empty [95%] |
|---|---:|---:|---:|---:|
| No history | 50.51% | 52.35% | +1.84 [1.24, 2.45] | — |
| Packed recurrent state | 61.81% | 63.61% | +1.81 [1.33, 2.27] | +11.27 [10.31, 12.19] |
| Response filter | 62.49% | 64.01% | +1.52 [0.97, 2.10] | +11.66 [10.26, 13.06] |

The difference between the two compact systems is +0.39 points [−0.42, 1.20] in favor of the filter. The systems use separate fitted heads. The filter also uses terminal rotation observations during its own training. The paired change relative to the no-memory improvement is −0.32 [−1.07, 0.41] for the filter and −0.03 [−0.54, 0.46] for the GRU. **The measured gain is consistent with better control even without stored evidence.** The 11-point margins over empty quantify the value of the whole memory-equipped system. A comparison among trained retention policies would require the same frozen world model and an eligible task.

### Where do actions fail?

Give each controller its chosen first stroke and the best continuation possible with its code and quantized measurement, assuming an oracle knows the complete fixture table. The difference to the best possible controller using the same code measures the cost of the first stroke. The remaining difference to the actual score measures the cost of the continuation. Values below are percentage points. Both decisions can change with the model, so the split depends on this ordering.

| History | Initial stroke loss, old → new | Continuation loss, old → new |
|---|---:|---:|
| Empty | 2.11 → 2.25 | 5.16 → 3.18 |
| GRU | 2.81 → 2.68 | 5.39 → 3.71 |
| Filter | 2.33 → 1.81 | 4.41 → 3.41 |

### Checks and scope

The primary filter result leaves 9.08 points [8.15, 10.04] to the 73.09% physical ceiling. This is a finite-bank rejection. The interval includes ten for new fixtures. For a controller constrained to an independent three-bit field per package, the [exact known-fixture optimum](capacity.md) is 72.93%. Even that policy needs the fixture's complete response table.

The new model was fit separately for seeds 17, 29 and 43. Respectively, success was 64.13%, 63.78%, 64.11% for the filter, 63.80%, 63.07%, 63.98% for the GRU and 52.30%, 52.43%, 52.30% without history. Paired intervals resample 48 development fixtures 20,000 times, averaging siblings, requests and fitted seeds together. The landscape of earlier development results was known. No new confirmation families entered this analysis.

The saved checkpoints reproduced all actions. A new [live evaluation](../../scripts/aggregate_results/fetch_turn_decision_live.py) ran 288 MuJoCo deliveries with seed 17, both faces and all three controllers. It queried only the selected prefix's measured response, then executed the chosen continuation. Every decision and 20-tick trace matched the bank exactly. The 64 calibration writes interleave recorded independent packages. The physical trajectories are repeated measurements on these setups.
