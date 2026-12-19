# Freshness when one or both sliding surfaces change

This is a scheduling pilot on the 48 tilted **training** fixtures only. Follow [E4 and F1](../../docs/context-retention-for-pretrained-world-models.md#8-experiment-e--physical-intelligence-benchmark). Reuse [the existing launches](../slide_next_20261214/diagonal.md) without collecting new trajectories. A reset separates each command from the next. The two sliding patches are replaceable between shots while the support geometry and seam stay fixed. Every action is a measured trajectory of that precise configuration, with no interpolated dynamics. No developer or confirmation bank is used. No learned selector.

**Hypothesis.** When one near/far patch pair changes close to delivery, older contacts should still help on the other side. The tilted seam makes the command side an imperfect guide to which patch was involved. Planning writes according to which records remain useful at delivery may then beat updating a compact system estimate. A simultaneous late replacement is a control for the possibility that just remembering the last two shots suffices.

## Calendar

Each experiment uses a fixed public maintenance calendar. The public clock indicates the command index. All controllers can infer exactly when each replacement happens and which patch is replaced. No controller observes friction, whether a redraw changed its value, the seam angle or the sibling index. No extra stream of maintenance records is supplied or retained.

- Static. No replacements.
- Left late or right late. Replace one patch immediately after probe 6. Report both orientations and their equal average.
- Staggered. Replace one patch after probe 3 and the other after probe 6. Test both orders and their equal average.
- Both late. Replace both patches after probe 6.

Enumerate each of nine final configurations equally, crossed with nine independent earlier draws. Keep unused redraws as duplicate rows with equal weight. Replacement can reproduce the same material with probability one third. Reuse the original eight calibration commands, 16 delivery choices and eight equiprobable **late** targets for every schedule. Pair all contrasts by fixture. Report descriptive intervals resampling whole fixtures. Finite draws are exact within a fixture. The shared training folds preclude independent confirmation.

## Comparisons

A token contains the command ID (4 bits), measured axial displacement quartile fitted per command (2 bits), and interval before probe 4, probes 4–6 or probes 7–8 (2 bits). This costs one byte including age. The lower sensor resolution relative to the earlier pilot is shared by every calendar, including the static reference. At most two tokens persist. The system ID instead stores two bytes of quantized belief. Full history, recent-only and privileged best common and individual actions provide separate references.

Use the same four training folds by seed modulo four. Train on 36 fixtures and score the other 12 in turn. Use the empirical model of the prior tilted study with 1 mm geometry bandwidth and displacement likelihood exp(−2 times squared quartile error), rescaling its octile coefficient of 0.5. Geometry enters at delivery only. The training bank provides crossed alternatives and their patch correspondence for transition estimation. Test alternatives remain hidden. At a scheduled replacement, marginalize the changed side and redraw uniformly in each training fixture, leaving the other side and fixture identity intact. Compare with processing the same observations as if the materials were static.

Use a feasible causal reference that considers each retained pair in the three-token pool, predicting final actions and maximizing their mean estimated success under the pool over all goals. Future sensor readings are unknown. A blind version ignores maintenance when writing and a second ablation ignores it only at readout. Compare FIFO, first, reservoir, first/last, one middle-speed command per sign and standalone predicted goal coverage. Coverage knows the calendar. The change-aware streaming system ID tracks a marginal over three training response classes on each patch, updates with the joint likelihood from the training grid, quantizes immediately and resets the replaced side to uniform. Only the final action planner sees the goal. Report a retrospective ceiling over every zero-, one- and two-token subset shared by all goals under the same decoder.

A candidate warrants escalation only if the fitted history gain is at least 15 points, a feasible two-byte policy recovers at least 70% of that gain and it has a plausible ten-point advantage over the compact controls. This pilot cannot qualify a task by itself. A failure stops expansion. Preserve negative results. Use one local CPU thread.
