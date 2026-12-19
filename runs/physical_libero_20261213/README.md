# A plate can reach the stove even when its final position is wrong

**The precision version needs history. It still fails the ten-point margin for adaptive selection.** A Panda arm pushing a plate in LIBERO-Goal reached the native target on 14 of 16 development resets under the original friction using one fixed motion. Varying friction usually left a common successful action. Requiring a particular part of the target changed that. With the precision goal, calibration images raised success from 25.00% to 44.44%. Two images at fixed times already reached 41.67%.

[Decision protocol](protocol.md) · [Vision protocol](vision_protocol.md) · [Memory controls](e3_protocol.md) · [Reproduction and audits](reproduction.md) · [Roadmap](../../docs/context-retention-for-pretrained-world-models.md#8-experiment-e--physical-intelligence-benchmark)

| Initial hover | Press | Slide | Native success |
|---|---|---|---|
| ![Panda approaching the plate](fixture/friction_1_t000.png) | ![Gripper pressing the plate](fixture/friction_1_t016.png) | ![Plate moving laterally](fixture/friction_1_t060.png) | ![Plate reaching the original target](fixture/friction_1_t076.png) |

The four images come from a separate replay of upstream initial fixture 0, action 0 and the native coefficient 0.95. The same motion achieved native success at all three friction values, yet the lateral positions at success were 212, 200 and 172 mm. Those are different outcomes for a precision task. The test images used for scoring were rendered separately at 128 × 128 pixels.

## What was actually evaluated?

We used [upstream LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) with its Panda robot, OSC pose controller and MuJoCo dynamics. The task is [push the plate to the front of the stove](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/bddl_files/libero_goal/push_the_plate_to_the_front_of_the_stove.bddl). Our action set consists of 16 physically executed push policies. They combine four pressure and duration profiles with four lateral strokes. Each servo receives robot proprioception. The simulator evaluates the native predicate after each command. All branches stop at first native success or the end of their action sequence.

- **Native-dynamics check.** The original friction and original predicate are unchanged. The common scripted approach, controller canonicalization and a discrete motion menu are experimental choices. The fixed motion was selected on the 12 training resets. Its 14/16 result describes a single task and controller, so it cannot be compared with official suite averages.
- **Matched friction study.** The initial plate setup is the same within each family. The calibrated plate's sliding friction is 0.60, 0.95 or 1.35 with equal probability. The property remains unmarked. We explicitly restore the setup between three calibration strokes and the decision. The four most recent camera images and commands were identical across siblings for all 28 resets. This design assumes repeatable repositioning, with no natural long distraction period.
- **Precision goal.** After calibration the target specifies one of three lateral coordinates (180, 210 or 240 mm). Success requires the native predicate and a center within 9 mm of the requested coordinate at first success. The same action table scores all goals. The requested strip is a separate development variant. It was specified before procedural resets after seeing the pilot fixture.

The E3 planner receives camera frames, a public frame clock, the action menu and the final request. A separate proprioceptive study uses measured gripper coordinates and previous commands. Neither planner receives friction, simulator poses, true contact events or future outcomes at deployment. The outcome model is a five-neighbour estimator trained on 36 calibration histories with success labels for each motion. It is a task qualification tool. There is no pretrained world-model comparison here.

## F1 · Does hidden physics change the action?

| Metric | Original goal across frictions | Precision across frictions |
|---|---:|---:|
| One best action shared across siblings, with reset identity | 83.33% | 37.50% |
| Best available action separately for each state | 87.50% | 62.50% |
| Gain from knowing state, points [95%] | +4.17 [0.00, 10.42] | **+25.00 [18.75, 31.25]** |
| Reset and goal pairs with no shared optimal action | 12.50% | 60.42% |
| Decisions where no candidate works | 12.50% | 37.50% |
| Recent camera only | 75.00% | 25.00% |
| All seven historical camera samples plus recent | 75.00% | 44.44% |
| Fitted RGB history gain, points [95%] | 0.00 [0.00, 0.00] | **+19.44 [13.19, 25.69]** |
| Fitted proprioceptive history gain, points [95%] | +2.08 [0.00, 6.25] | +14.58 [6.94, 22.92] |
| Gripper-motion summary gain over recent proprioception, points [95%] | +2.08 [0.00, 6.25] | +15.97 [8.33, 24.31] |

The state calculation gives each reset the best action across matched friction alternatives. It allows ties, including all-fail cases. It grants the shared-action planner the reset identity, so it differs from a fitted recent-only policy. The camera estimate compares two fitted policies. We did not equate visually distinct resets. The point estimates justified E3 on the precision variant. The RGB interval includes gains below 15 points. [Proprioception and state records](summary.json) · [Vision results](vision_summary.json)

## E3 · Could any choice of two frames clear the threshold?

The budget allows two raw RGB frames plus indices (98,306 bytes). The causal reference sees the incoming frame, its two surviving frames and the time. It estimates the success of each surviving pair's preferred actions using all three visible images, then keeps one pair for the three equally likely future requests. The advance-goal variant knows the actual request. Both are feasible greedy references with no optimality guarantee. [All paired results and retained paths](e3.json)

| Policy or diagnostic | Precision success | Persistent bytes beyond recent | Model evaluations per request |
|---|---:|---:|---:|
| Recent only | 25.00% | 0 | 1 |
| All seven historical images | 44.44% | 344,064 | 1 |
| **Causal two-frame reference** | **40.97%** | 98,306 | 21 |
| Greedy reference with advance goal | 39.58% | 98,306 | 21 |
| FIFO | 38.89% | 98,306 | 1 |
| Uniform reservoir, exact mean over pairs | 36.38% | 98,306 | 1 per realized pair |
| Scheduled contact frames | 26.39% | 98,306 | 1 |
| **Fixed first two calibration endpoints** | **41.67%** | 98,306 | 1 |
| First and last frame | 39.58% | 98,306 | 1 |
| All seven at 64 × 64 | 38.89% | 86,016 | 1 |
| Streaming 32 × 32 response differences | 31.94% | ≤24,576 | 1 |
| Learned recurrent state | 31.94% | 64 | 11 updates and 1 head |
| Reactive second choice after press | 23.61% | 0 historical | 2 |
| Privileged best continuation inside the reactive profile | 41.67% | Diagnostic | All 4 strokes |
| Privileged best pair shared across goals | 46.53% | Diagnostic | All 21 pairs |
| Privileged best pair per goal | 46.53% | Diagnostic | All 21 pairs |
| Privileged best physically available action | 62.50% | Diagnostic | All 16 actions |

The recurrent policy trained a separate GRU and output head with seeds 17, 29 and 43. Their success rates were 32.64%, 31.94% and 31.25%. The otherwise fixed camera estimator compares frame content at shared acquisition times. The causal reference evaluates the visible triple and all three possible pairs at each of five overflows, then makes one final prediction. Alternative action sets, feedback controllers and world models may change the ranking. The reactive baseline can change its lateral stroke after the downward motion. It cannot generate a new continuous trajectory.

The reference recovered 82.14% of the fitted full-history gain. It trailed the fixed pair by 0.69 points [−4.86, +2.80]. The advance-goal approximation selected a different action in 10 of 144 cases. Its lower mean does not imply that extra information is intrinsically harmful.

**Upper bound.** For each episode and goal, let the frozen planner choose action a(P) when supplied frame pair P. Any selector whose only output is exactly two unmodified time-indexed images must realize success at most max over P of success(a(P)). This also bounds randomized selectors in expectation. We enumerated all 21 pairs separately at each of 144 decisions, allowing the choice to see the goal and the true outcomes. The resulting advantage over the fixed pair was **4.86 points [1.39, 9.03]**. Even this privileged choice misses the ten-point margin on these cases. The bound does not cover other decoders, latent summaries, variable numbers of frames or arbitrary continuous actions.

**Decision.** Retain the original goal as a low-decision-value control and the precision variant as evidence that history can matter in a standard robotic simulator. The current frozen pair decoder cannot establish the required adaptive-selection benefit. Do not advance this version to F2 or F3. Of 144 precision decisions, 54 lack any successful candidate, and the decoder cannot recover all of the other available successes. Both the action menu and the mapping from selected images to actions matter.

All intervals above resample whole resets 20,000 times, preserving three friction siblings, future goals and trained seeds. The 16 evaluation resets are development data. The confidence intervals condition on the fitted models and are unadjusted for exploratory analyses. The same 48 physical siblings underlie all 144 precision decisions. No independent confirmation claims follow.
