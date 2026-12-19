# Which robot slides actually require selective memory?

**The robot uses history. On the measured tasks a tiny system estimate or a simple rule preserves much of its value.** We tested the [roadmap's F1 and E3 criteria](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) on controlled variants of [Gymnasium Robotics FetchSlide-v4](https://robotics.farama.org/envs/fetch/slide/). Related experiments use [LIBERO-Goal with a Panda arm](../physical_libero_20261213/README.md) and [PushT](../roadmap_20261212/physical.md). Each has its own outcome and controls.

**[Fresh replication with two colliding pucks](replication_results.md).** The 146-byte estimate scored 76.62% across 48 additional setups at 80 probes. The two-record reference scored 65.09%. Even knowing the actual outcome of every allowed action could improve on the estimate by only 4.44 points [3.24, 5.74]. The report includes a [plot](replicate.png), the sensor noise check and the scope of the bound.

![A recorded push and paired differences for 48 fresh fixtures](surface_transfer.png)

## Decision and inputs

The Fetch gripper drives a puck for 26 control ticks at 40 ms per tick. The planner commits to one of 16 commands. In the primary single-puck screens, exploration uses eight probes in random order, the fixture reseats the puck, and a requested landing point is revealed only after all writes. The outcome is 3D distance below 50 mm and no fall or exit. State is restored for each candidate, so changes in success can be attributed to the action under the tested physics. Calibration includes deterministic repeats of some candidate commands. [Cross-speed tests](crosscal_results.md) and [joint impact](collision.md) separate calibration and delivery.

A token is an instrument measurement of motion plus a command tag, packed together into one byte. The selector has no simulator parameters or future goal. This tests physical decision value with a small observation interface. It does not establish performance from RGB, under continuous unreset exploration or with a pretrained video world model. The [LIBERO study](../physical_libero_20261213/e4/README.md) tests streamed RGB under a separate budget. The tasks use released simulators, but these scores are specific to the altered setups and discrete controllers. They are not standard suite scores.

**Fixture correction.** In the design notes, references to a resting or stationary puck mean a four-step window of zero commands. Small settling motions persisted. Across the original single-puck development banks the first-to-last 3D displacement over that window was below 0.85 mm. The comparison relies on identical observations across siblings, verified after restoration. It does not require zero physical velocity. The new two-puck audit measures how much uncontrolled motion can count toward success.

## Single-puck findings

Success is in percent. Every row uses 48 development resets, each carrying its own matched groups of alternative physical properties, goals and actions. The last three views reuse the same **fresh** 48 resets across surfaces. All intervals are conditional on the observed controls and training seeds. Models and sensors vary between studies. Compare within a row.

| Setting | Recent | Full | Two records | Strong control | Lead in points |
|---|---:|---:|---:|---|---:|
| One material | 30.21 | 93.61 | 92.92 | Projected belief 93.17 | −0.25 |
| Three materials | 40.63 | 88.47 | 86.81 | Projected belief 85.02 | +1.78 |
| Three materials and offset mass, original estimator | 26.31 | 64.14 | 62.96 | Two response sums and drift 60.91 | +2.05 |
| Same data, exact bin for tested commands | 26.31 | 67.84 | 65.49 | Goal coverage 62.04 | +3.46 |
| Fresh resets, in range | 27.62 | 68.84 | 67.64 | GRU 64.57 | +3.07 |
| Fresh resets, smoother middle | 12.81 | 60.82 | 57.16 | GRU 54.70 | +2.46 |
| Fresh resets, rougher middle | 11.27 | 36.28 | 33.63 | GRU 36.39 | −2.77 |

The two-record reference scores each possible surviving pair under a forecast formed from the two saved records and the new one. It drops one record permanently. The final planner reads the retained pair only. This is a feasible causal policy. It is neither an exact solution of the physical control problem nor a trained RL selector. It usually spends four forecast evaluations per overflow and one at the end. The original instrument and projected belief tests count shared model data separately from the two persistent episode bytes. For example, the belief control has a large shared codebook. The recurrent control packs two quantized coordinates and has its own learned decision function. Shared-model controls retain actual tokens and use the identical final forecast.

- [Constant versus heterogeneous friction](filter_results.md) and [independent audit](audit.md) show why a 2-byte belief can close the gap left by fixed frames.
- [Mass distribution and estimator change](load_results.md), [calibrated summaries](summary_results.md), [recurrent audit](load_audit.md) and [one to eight slots](capacity_report.md) isolate the source of improvements. A sign of lateral drift helps most when predicting the command that produced it.
- [Revealing the goal before, during or after exploration](goal_time_results.md) reduced the two-byte projection's advantage by four points between late and early disclosure. Simple ranking captured most of the benefit.
- [Fresh surface audit](transfer_audit.md) reproduces all score differences. One numerical tie changed a launch on the original full-history baseline. Both launches succeeded. [Feedback during contact](servo_results.md) measures the advantage of reacting during the launch under a separate menu.
- [Paired landing and goal timing](coordination_results.md), [multi-fixture controls](compact.md) and [unobserved release speeds](crosscal_results.md) reuse recorded trajectories. They do not add independent physical resets. A search of 448 training speed menus found no ten-point average advantage.

## Coupled collisions

The [two-puck study](collision_results.md) uses contacts in one joint scene. Separate launch measurements carried strong evidence about friction. Reconstructing mass required a much more precise measurement of gripper motion. The [contact audit](collision_audit.md) confirmed that the gripper never touched the target puck and every successful joint outcome required a collision.

At full simulator precision, the [fixed sampling control](thin_report.md) reached **77.82%** with 776 bytes, within 6.25 points of perfect action selection. At 0.1 mm, the strongest pair that could be picked with full knowledge of outcomes led this control by 8.47 points under the fixed decoder. The [paired 95% interval](joint_checks.json) was 6.53 to 10.46 points, so this sample does not rule out a ten-point population effect.

The [longer calibration study](length_results.md) used 34,560 new physical trials. Its best simple identification control accumulated weak evidence about mass in 146 bytes. With 80 probes it reached 80.00% versus 65.93% for the two-record reference. The [verification](likelihood_checks.md) found that even perfect action choice could add only 4.07 points. This is a physical control result using supervised parameter estimation.

[Reproduction](reproduction.md) · [Experiment design](../../docs/context-retention-for-pretrained-world-models.md#8-experiment-e--physical-intelligence-benchmark)
