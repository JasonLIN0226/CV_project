# H · Can an offline cabinet-restoration policy adapt between visits?

This is a development diagnostic under [Section H](../../docs/context-retention-for-pretrained-world-models.md#11-experiment-h--online-memory-learning). The [existing pilot](../room_feedback_20261211/README.md) has a working offline two-view selector, accurate binary actuation and a compact streaming control matching the full-history forecast. That control makes this a test of adaptation within a fixed representation. It cannot qualify this environment for F2/F3.

## Deployment

Use only the original training and development kitchens, the pinned AI2-THOR Linux simulator and supplied camera waypoints. For independent streams indexed 0 to 4, use source layout 1 to 5 and paired destination 21 to 25. Each has 24 visits in the source, 24 after switching to the destination and 24 back in the source. The source was seen in offline fitting. The destination was unseen by the fitted policy and has been studied on development data. Keep all parameters, optimizer states and replay contents across both boundaries.

Seed each stream with 388210 plus its index. Generate fresh independent episodes with uniformly sampled original arrangements and resets. Sample two random permutations of the three sites, four random revisits, a random view on every visit, and five common reset views. Reassemble these visits from previously recorded physical camera frames. Issue the request after streaming the archive. Source requests are uniform and destination requests have probabilities (1/8, 3/4, 1/8) over the three sites. This is a combined change in layout and request distribution. It cannot isolate either contribution.

Commit all forecasts and commands before executing a physical restoration. For each distinct command chosen in an episode, set the common reset, visit the supplied pose and execute the selected action in AI2-THOR. A command already satisfied requires no change. Share the resulting transition among policies selecting the same command. Require a successful visit and agreement between the realized, selected and independently recorded post-command states. Fail the stream on disagreement and preserve the failure. The evaluator compares the measured final state to the recorded intact state. Each arm receives its own binary success only after acting. With verified binary execution, the correct restoration command is the command on success and the opposite command on failure.

## Matched updates

Use seeds 17, 29 and 43 and the archived final-query supervised selector and shared RGB world model from each seed. Verify the original offline forecasts before deployment. The planner reads only two retained records, the four recent observations and the late request. Use the original greedy selector and a fixed positive-command threshold of 0.5. Compare four conditions from identical weights.

| Condition | Selector | World model |
|---|---|---|
| Frozen | Fixed | Fixed |
| Selector | Update | Fixed |
| World model | Fixed | Update |
| Joint | Update | Update |

Adapt the world model through six parameters, a slope and bias per site applied to the logit of the retained mean probability. Initialize at identity. Keep the 0.5 prior for a missing site. Keep the selector's per-frame features fixed. Optimize the exact expected terminal Brier loss over the selector's deletion paths at temperature one. Both gradients in the joint arm use the same loss before either update. Parameters remain fixed throughout each episode. Use AdamW, zero weight decay, learning rate 0.001 for the selector and 0.03 for the six parameters, joint gradient clipping at 1.0. Make one update after each episode over the latest eight episodes, filling the buffer from empty. Each stored episode contains 15 × 12 float32 features, one unsigned byte identifying the requested site and one unsigned byte for the inferred correct command. Limit replay to 5,776 data bytes plus bounded indexing. Isolate this training data from the planner. Discard observations outside the buffer and reset episodic memory between visits.

For each of the three adaptive rules also train an **offline-only** reference from the same initialization before deployment. Use 72 updates on trajectories generated with the source schedule in training kitchens 6–16, seed 588210 plus stream index. Use that arm's chosen action and the corresponding measured training transition. Match update count, batch sizes, exact graph, optimizer and learning rates to its online counterpart. Keep all three offline references fixed throughout deployment. Include a recent-only rule and the existing 15-byte site summary as diagnostics. Account for original pretraining as shared and report measured elapsed time separately.

## Outcomes

The primary comparison is destination restoration success for joint online updates minus compute-matched joint offline training. Report all other comparisons as diagnostics. Report total reward, Brier loss before each update, success in consecutive eight-visit blocks, change per interaction between first and last blocks, and return performance relative to the end of the initial source phase. Use the first completed destination block at or above the final source block's success as a descriptive recovery time. Mark failure to reach this level within 24 visits as censored. Record the first post-shift action separately. Report paired 95% percentile intervals across five independent layout pairs, resampling 20,000 times at seed 20261212 with all methods, seeds and visits in each pair held together. These conditional intervals have limited precision. A positive point estimate alone cannot support an improvement. Do not tune or inspect confirmation families.
