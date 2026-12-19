# How long does earlier physical evidence remain useful?

**Even after suppressing the last 80 historical updates, a small response estimate improved push success by 18.13 points over storing just the initial pose.** That secondary difference had a paired 95% interval of [13.82, 22.26]. The primary effect of suppressing those updates was −1.98 points [−4.17, +0.17], leaving the advantage of continuing to update unresolved.

[Prespecified design](protocol.md) · [Family and seed results](age_26510841.json) · [Tests and run](job-26510841.log) · [Implementation](../../scripts/evaluate/physical_age.py)

A block experiences three probes before the agent must pick one of 16 pushes to reach a requested angle. The writer accumulates a 32-byte response estimate from RGB-derived poses and the applied commands. At a known cutoff it stops updating. Every controller receives the same four most recent poses and commands at decision time and one outcome-model call. The development decisions occur at clocks 187–219. In the 80-step condition the last update occurs at clocks 103–135. Physical trajectories, goals and available actions stay fixed.

| Historical updates suppressed | Push success | Difference from all updates, points [95%] | Changed actions |
|---|---:|---:|---:|
| 0 | 65.56% | Reference | 0% |
| 5 | 66.04% | +0.49 [−0.31, +1.32] | 10.14% |
| 10 | 65.80% | +0.24 [−0.52, +0.97] | 9.86% |
| 20 | 66.35% | +0.80 [−0.14, +1.77] | 9.93% |
| 40 | 65.52% | −0.03 [−1.39, +1.25] | 13.26% |
| 80 | 63.58% | −1.98 [−4.17, +0.17] | 24.13% |
| All except initial pose | 45.45% | −20.10 [−23.51, −16.42] | 43.02% |

Recent observations alone reached 33.19%. Full-history features reached 67.33%, and the best push available in hindsight reached 74.79%. The three individual effects at 80 steps were −1.98, −1.88 and −2.08 points. The refit with all updates reproduced every archived action. A local check reproduced all 40 reported intervals from the family means.

**Scope.** The cutoff uses the known length of the trajectory. Changing it changes which interactions are observed by the summary. The simulator's elapsed time is identical in all conditions. Separate action models were fitted for each access schedule with a fixed writer, so this comparison cannot establish an advantage for a learned selector. The one-station cap and observation interface are those of the original E4 control. Intervals condition on three fitted seeds and use 20,000 common draws of 32 development families with all six siblings and five goals kept together. No new simulator or confirmation episodes were used.
