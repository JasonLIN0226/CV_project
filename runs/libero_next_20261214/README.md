# A loaded plate needs history, and one bit can be enough

**The Panda delivered the package on 184 of 192 requests with full calibration history and 90 with recent observations alone. A single bit from the last calibration observation reached 186.** Even a privileged choice of up to two observations per request reached only 187. The revised task provides strong evidence that earlier interactions can improve physical decisions. It fails the [E3 requirement](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) for comparing adaptive retention against compact alternatives.

![Panda pushes the same loaded plate on two surfaces. Changing the push corrects a 41 mm overshoot.](delivery.png)

The simulator replay shows development placement 15113 with package friction 0.08. The same arm motion delivered the package at 214 mm on one surface and overshot to 251 mm on another. Changing the press height and duration restored delivery at 211 mm. Both motions belong to the original and revised menus. Success rates beside the plot use the revised menu. The camera is for illustration. The planner uses tracked coordinates.

[Initial design](protocol.md) · [Low traction](slide_protocol.md) · [Menu revision](short_protocol.md) · [One-bit check](bit_plan.md) · [Reactive check](feedback.md) · [Reproduction and limitations](reproduction.md)

## What was tested

We modified the LIBERO-Goal plate scene in MuJoCo. A Panda with closed fingers pushes a plate carrying a cream-cheese package. Both objects move freely. The controller must deliver the package to a requested coordinate without losing it during the push. We varied the plate and package friction coefficients independently and left them visually unmarked. The two masses are approximately 115 g and 62 g after scaling the original assets. This is a new task in the existing simulator, separate from the official suite objective.

Three 20-command calibration motions provide 60 historical observations. The arm must then choose among 16 motions before learning how the load responds during delivery. Each motion has a specified height, speed cap and duration, followed by withdrawal. The goal is revealed only after calibration. The requested y positions are 180, 210 and 240 mm with an 8 mm tolerance. We also enforce a lateral tolerance, final plate contact, a final centering constraint and an irreversible loss criterion during motion. The [protocol](protocol.md) defines each threshold.

The policy sees the clock, the prescribed calibration sequence, and an idealized tracker of the plate and package centers in the horizontal plane rounded to millimeters. We obtained those centers from the simulator. No learned detector was tested. The gripper servo uses proprioception to execute a command. The planner receives no material label, true contact sensor or future motion except in explicitly privileged diagnostics. Calibration and delivery restart from the same physical fixture. The same four observations from the end of positioning represent the recent window. This design tests repeatable calibration. It leaves continuous exploration and long natural delays untested.

The action estimator predicts success for every candidate from five nearest training trajectories with ties. Twelve placements supplied training examples and 16 separate placements supplied development decisions. Four material combinations and three possible requests per placement give 192 requests per condition. The same physical branches can answer different goals. Each interval resamples the 16 placements 20,000 times, preserving all related outcomes and paired methods. Results are exploratory and conditional on the fitted rules. Variations reuse placements.

## Why we changed the action menu

| Delivery outcome | Original friction range | Lower traction¹ | Shorter pushes available |
|---|---:|---:|---:|
| Best common action for a known placement and request | 68.75% | 59.38% | 52.08% |
| Additional knowledge of plate friction | 73.96% | 81.25% | 97.92% |
| Additional knowledge of package friction alone | 73.96% | 59.90% | 52.60% |
| Best action with full physical state | 83.33% | 83.33% | 100.00% |
| Placement and goal pairs lacking a shared optimum | 58.33% | 60.42% | 97.92% |
| Recent observations | 58.33% | 54.17% | 46.88% |
| All 60 historical observations plus recent | 66.67% | 79.17% | 95.83% |
| State gain over the common optimum, points [95%] | +14.58 [10.94, 18.23] | +23.96 [20.31, 27.08] | +47.92 [45.31, 50.00] |
| Fitted history gain over recent, points [95%] | +8.33 [3.12, 13.54] | +25.00 [19.79, 29.69] | +48.96 [44.27, 53.12] |

¹ Plate friction was 0.24 or 1.05 in the original screen and 0.04 or 0.24 in both sliding screens. Package friction was 0.08 or 1.10 throughout. The rows for knowing the materials are conditional optima on the executed table, granting placement identity. The fitted gaps can exceed the state gain since the learned recent-only predictor falls below the common optimum.

1. **[Original screen](results.json).** History distinguished the joint material settings in 81.25% of cases versus 25% from recent inputs in a separate labeled diagnostic. The improvement in delivery missed the 15-point criterion. Merely positioning the plate while ignoring cargo gave a smaller history gain of +2.08 points [−3.65, +7.29]. We stopped the original condition before testing selectors.
2. **[Lower traction](slide_results.json).** Reducing plate friction made motion after release consequential. The history criterion passed. However, at 0.04 all motions missed the nearest destination. Every other combination of material and request was reachable at every placement. The nearest target accounted for the entire 16.67% failure floor.
3. **[Menu revision](short_results.json).** We then moved all four durations in each profile three commands earlier. This required four new pushes per material and placement and kept the menu at 16. All 192 requests now had a successful action. The history advantage grew to 94 additional deliveries. Because this change responded to development failures, it needs independent replication.

## Does a learned selector have room to improve?

The memory allowance is 18 bytes beyond the current observation, clock and common recent window. The two-record reference stores up to two four-coordinate int16 records and their one-byte timestamps. At each overflow it scores the actions implied by each surviving pair using the full visible triple. It greedily maximizes predicted success over equally likely later requests. This is a feasible causal approximation. Its optimality is unknown.

| Controller | Original friction range | Sliding | Sliding, shorter pushes |
|---|---:|---:|---:|
| Reaction after the common push prefix | 58.33% | 57.29% | 53.65% |
| Profile chosen to allow later adjustment | 60.42% | 52.60% | 52.08% |
| Per-stroke y displacement of both objects, 12 bytes | 64.06% | 79.69% | 96.35% |
| Four streaming projection coordinates, 16 bytes | 67.19% | 80.21% | 96.35% |
| FIFO | — | 77.60% | 94.79% |
| Uniform pair, exact expectation | — | 71.33% | 82.61% |
| Scheduled contact-phase samples | — | 55.73% | 51.56% |
| First and last samples | — | 78.12% | 95.31% |
| First two stroke endpoints | — | 78.65% | 95.31% |
| Greedy causal reference | — | 77.60% | 94.79% |
| Same approximation with early goal access | — | 77.60% | 94.79% |
| Privileged best single record per request | — | 79.69% | 96.88% |
| Privileged best zero, one or two records per request | — | 80.21% | 97.40% |
| One-bit diagnostic, 1 byte | 63.02% | 80.21% | 96.88% |

The causal reference recovered 93.75% and 97.87% of the full-history gain on the two sliding screens. With shorter pushes it kept the last two observations on 63 of 64 prefixes and chose the same motion as FIFO on all 192 requests. Its difference from the streaming projection was −1.56 points [−3.13, 0.00]. One pass with the greedy reference took a median 1.12 ms on the local CPU, compared with 9.35 µs for FIFO. The [timing check](reproduction.md#inference-costs-on-the-revised-menu) excludes tracking and physical execution.

The privileged bound enumerates all 1,770 pairs, 60 singletons and empty memory for the same final action estimator. It can use the observed outcomes to choose a memory per goal. Such a search upper-bounds every causal selector returning up to two original records to this estimator. Even this bound beats the projection by only +1.04 points [0.00, +2.60]. The 10-point margin is unattainable on these development cases under the frozen interface. This justified stopping before another recurrent fit, a learned selector, F2 or confirmation.

## Why one bit works

On the revised menu the value of knowing plate friction alone explains 45.83 of the 47.92 state-information points. The [subsequent one-bit diagnostic](bit.json) records whether the final calibration plate y exceeds 225.5 mm, the training median. For each bit and requested destination, it selects the action with the most training successes in that group. No material labels enter the fit. The bit separated the two sliding surfaces on all 64 development prefixes. The rule achieved 96.88% versus 48.44% for the same action lookup without the bit, a gain of 48.44 points [43.23, 53.13]. Its difference from full history was +1.04 [0.00, +2.60]. The privileged pair ceiling exceeded it by only +0.52 [−1.04, +2.08]. The extra package made the physical task more demanding, but knowing how far the plate slid on the final probe resolved most action uncertainty.

This shortcut uses knowledge of the tracked object, the calibration clock, the push direction and the two-level material distribution. In the original higher-friction comparison it improved over a constant training action by only 1.04 points [−3.65, +5.21]. These checks support using the revised task as a control for decision-relevant history. They provide no evidence for a generalizable learned retention advantage or pretrained world-model transfer.

## Checks and limits

[Replay](replay.json) · [Independent numerical checks](verification.json) · [Short-menu checks](short_results.json) · [Additional diagnostic audit](bit.json)

A MuJoCo numerical warning occurred on one training continuation in the first screen. Replay confirmed irreversible cargo loss at 7.000 s, before the warning at 8.122 s. Its terminal pose is unreliable. Varying that plate-only training label over all possible outcomes left the recent, full and displacement success rates unchanged. Neither sliding comparison uses that condition. All 24 sampled decision replays from disk matched exactly. We also re-executed [all 418 distinct motions](reproduction.md#execution-audit) selected by the 13 recorded controllers on the revised delivery menu. Each replay matched the complete original trajectory. No development trial left the workspace. The observation channel, small number of placements, post hoc changes and finite action sets limit interpretation.
