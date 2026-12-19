# Does memory change the best physical action?

**TL;DR** History changes which push succeeds in all three designs. A fixed pair nearly matches full history in original v4. A 64-byte physical response summary remains competitive even with randomized contacts, two hidden properties and a late choice of object. **None qualifies for F2.** No confirmation families were evaluated.

| Development gate | Required | Original v4 | Three interactions | Two stations |
|---|---:|---:|---:|---:|
| Matched state value, pp | ≥15 | 40.00 | 39.91 | 40.83 |
| Fitted full history over recent, pp | ≥15 | 31.60 | 32.50 | 34.13 |
| Causal reference recovery | ≥70% | 82.0% | 61.6% | 41.8% |
| Causal minus strongest simple, pp | ≥10 | −5.14 | −11.94 | −18.09 |
| Ceiling minus strongest simple, pp | Diagnostic | 8.26 | 3.51 | 9.24 |

The first row uses uniform interventions at matched recent observations. All other rows use natural factual histories and a fixed open-loop execution budget. The strongest simple comparison includes separately fitted readers. See each experiment below for shared-reader, feedback and uncertainty checks. The causal references are feasible policies selected from finite menus, with no claim to optimality. A negative separation therefore diagnoses the tested design. The empirical ceiling check is independent of that approximation.

All results are exploratory development measurements. The original pilot uses 128 archived training families and 32 reused validation families. The extension uses a new development generator, and the two-station pilot reuses the extension logs in disjoint pairs. The [task plan](plan.json), [reader plan](reader_plan.json) and [bounded-control plan](controls_plan.json) specify the original comparisons. [One proposed redesign](redesign.md) targets time-varying physical evidence while retaining the same gates.

## F1. Which physics changes a decision?

The block has three possible centers of gravity and no marker. Every natural episode starts with a probe, followed by retreat and an idle gap. At the decision the goal is revealed. The controller chooses one of 16 lateral offsets to achieve a rotation of −30°, −15°, 0°, +15° or +30° within 8°, while keeping the block and pusher in bounds. Commands come from the visible T geometry and latest pusher command. The physics simulator supplies outcomes.

**Intervention at fixed recent context.** Natural v4 siblings look different after a push. Pooling their current pixels as identical would distort the comparison. Instead the simulator reproduced every validation query under all three gravity centers with the same recent history. All 288 four-frame RGB and command checks matched. Replaying the true continuation returned every keypoint within 3.5 × 10⁻¹³ px. Under a uniform intervention on the hidden center, the best common action succeeded 46.67% of the time and the state-specific action succeeded 86.67%. This 40-point difference was identical in the 32 families. The two outer goals shared a best push. The other three goals had no common optimal action and each gained 66.67 points. These numbers apply to that controlled intervention. They are not bounds estimated under the natural history distribution.

**Fitted policies on natural histories.** A fixed color-and-shape extractor estimates the T position and angle from 96 × 96 RGB. An ensemble predicts the success of 16 actions for each late goal. All candidate outcomes used for fitting come from training episodes. The controls below have separately fitted readers with the same tree capacity, training data and seeds. Each point estimate averages three siblings, five late goals, and seeds 17, 29, 43 per family. Intervals are percentile 95% intervals from 20,000 paired family bootstrap draws, conditional on these seeds and goals.

| Observable context | Success | Gain vs recent, pp |
|---|---:|---:|
| Recent four frames | 47.36% | — |
| Empty historical input | 46.32% | −1.04 [−3.33, +1.25] |
| FIFO | 41.88% | −5.49 [−10.14, −0.97] |
| Random | 63.13% | +15.76 [+9.79, +21.67] |
| Frame 0 and frame 19 | 78.40% | +31.04 [+24.03, +37.85] |
| Visual contact proxy | 73.68% | +26.32 [+19.17, +33.47] |
| Time coverage | 73.13% | +25.76 [+18.33, +33.13] |
| Streaming response summary | 74.58% | +27.22 [+20.21, +34.10] |
| Full observed prefix | 78.96% | +31.60 [+25.56, +37.50] |

Full history beats the fixed pair by 0.56 points [−3.33, +4.79]. On these same natural queries the best of all 16 candidates with complete outcome access scores 86.67%. Even this ceiling is only 8.26 points above the fixed pair, below the planned 10-point margin. This is a sample-specific headroom check. Its agreement with the separate intervention's state success follows from this task's rotational symmetry and balanced classes.

**Representation check.** A separate classifier diagnostic uses hidden class labels only for probing. With matched training families, clocks and tree capacity, recent versus full-history accuracy was 32.64% versus 87.85% from RGB geometry, 29.86% versus 95.83% from exact simulator poses, and 25.35% versus 26.74% from a 16-component projection of frozen I-JEPA. Chance is 33.33%. The gap motivates checking readout and representation. It cannot establish that the original I-JEPA embedding contains no useful physical information. The fitted action results use engineered visual geometry and do not demonstrate acquisition by a pretrained world model.

[State interventions](state.json) · [Per-arm success, seeds, costs and intervals](decisions.json) · [Class probes](diagnostic_class_probes.json)

## E3. Is bounded adaptive selection needed?

The two-slot controls now share a reader trained on pooled retained inputs. Each action keeps two six-float records, with at most 16 additional bytes for state. The streaming summary and compact GRU each have 16 float32 values. Four recent frames remain visible. A causal reference chooses one rule for every future goal. A hindsight reference can choose a rule separately for each goal. Both optimize over nine predetermined irreversible rules on a training-only family split, then reuse the pooled reader refit on all training families. These are feasible references with no optimality claim.

| Control on the same natural families | Open-loop success |
|---|---:|
| Recent four frames | 47.36% |
| Full observed prefix | 78.96% |
| Causal bounded reference | 73.26% |
| Hindsight bounded reference | 73.54% |
| Fixed time, shared reader | 75.14% |
| FIFO, shared reader | 43.75% |
| Random, shared reader | 66.81% |
| Visual contact proxy, shared reader | 71.32% |
| Coverage, shared reader | 72.29% |
| Streaming response | 74.58% |
| Compact GRU | 57.43% |

The causal reference recovers 82.0% of the full-history gain, clearing the 70% threshold. It trails the fixed pair by 1.88 points [−3.75, −0.21] using the same reader. Goal access at write time adds only 0.28 points [0.00, +0.76]. This task fails the prespecified separation criterion. The first frame and the query expose most of the single displacement, explaining why a simple rule is competitive. [Pooled-reader details](controls_open.json)

### Reactive control

Every selected plan was replayed with the same additional visual feedback. The controller retracts when the RGB heading is within five degrees of the requested orientation or has just crossed it. Each rollout retains the same 32-command budget. This changes the executed action, so the open-loop ceiling and intervention gap above do not transfer to this comparison.

| Context | Success with feedback |
|---|---:|
| Recent four frames | 73.47% |
| Full history | 83.68% |
| Causal reference | 81.88% |
| Fixed time, shared reader | 82.50% |
| Streaming response | 82.22% |
| GRU | 76.74% |

The paired full-history gain shrinks to 10.21 points [8.13, 12.29]. This controller can stop before any push on zero-angle goals. All 1,512 unique deployed command-goal cases were simulated, including 993 early withdrawals. The 48,384 feedback steps are separate from initial qualification. [Feedback results](controls.json)

## Reproduction and scope

Run [the launcher](../../torch/physical_qualification.sbatch) from the project root on Torch via Slurm, with the project account. Stages are setup, test, collect --smoke, collect, score and controls. The launcher uses a private environment under scratch and pinned simulator dependencies. The shared original v4 inputs are read-only. F1 used 10,752 trajectories and 344,064 candidate steps plus 72,093 replay and audit steps. The six-query smoke check is separate. The physical output tables store final pose, success, angular distance, pusher travel, contacts and bounds violations under the scratch path cv_project_runs/reproduction/physical_qualification_20261212/branches. Branch tables and decisions remain in scratch. The synced JSON files report aggregate outcomes and timings.

[Simulator and matching](../../scripts/evaluate/physical_qualification.py) · [Fitted controls and probes](../../scripts/evaluate/physical_qualification_score.py) · [Shared reader, GRU and feedback](../../scripts/evaluate/physical_qualification_controls.py) · [Tests](../../tests/pusht/test_physical_qualification.py)

Torch jobs 26367408, 26367503 and 26367504 set up the simulator, passed three tests and verified the small replay. Jobs 26367505 and 26367569 performed the full F1 comparison. Job 26367809 saved the E3 open-loop choices, then failed during the optional feedback stage because a class index was used as a class name. Job 26368184 fixed the lookup, reloaded the saved choices and verified exact agreement with the original open-loop scores before simulating feedback.
Removing zero-degree goals still leaves a full-history gain of 26.13 points [21.09, 31.08] open-loop and 12.76 [10.16, 15.36] with feedback. Feedback closes part of the gap even when doing nothing cannot accomplish the goal. [Goal breakdown](marginal_values.json)

## Development extension with three interactions

The fixed early pair worked well because the original probe occurred immediately. The [revised generator](multi_plan.json) shuffles and time-jitters three continuous unmarked pushes, with independent variation in center of gravity and moment of inertia (1× or 1.8×). Transit uses visible geometry. No episode teleports an object. All 128 training and 32 development families passed the physical viability checks for all six siblings before testing their outcomes. Query times range from 187 to 219 commands.

All 1,152 matched intervention checks reproduced the four recent observations and commands. The first candidate replayed with no detectable drift. A best common action succeeded 46.74% of the time under the fixed-context, uniform six-state intervention. Knowing the hidden state gave 86.65%, a 39.91-point increase [39.81, 40.00]. The factual best action on the natural samples scored 86.67%. The small difference illustrates why the two distributions have separate estimates. [State results](multi_state.json)

| Input on the same development families | Fitted separately | Shared two-record reader or indicated alternative | With feedback on column 3 |
|---|---:|---:|---:|
| Recent | 51.18% | 51.18% | 75.14% |
| Empty | 50.69% | 50.69% | 74.90% |
| Full observable history | 83.68% | 83.68% | 85.73% |
| FIFO | 47.33% | 49.10% | 74.41% |
| Random | 66.74% | 64.90% | 79.55% |
| Frames 0 and 19 | 64.17% | 63.30% | 78.96% |
| Visible contact proxy | 66.60% | 64.10% | 79.24% |
| Time coverage | 81.01% | 71.22% | 81.60% |
| Causal reference | — | 71.22% | 81.60% |
| Hindsight reference | — | 71.22% | 81.60% |
| Streaming response, 64 bytes | 83.16% | 83.16% | 85.56% |
| Recurrent, 64 bytes | — | 59.48% | 77.95% |

The fitted full-history gain is 32.50 points [29.41, 35.52]. All three selection seeds favored time coverage. With one pooled reader, the causal rule recovers 61.6% of the gain and trails the streaming response by 11.94 points [7.88, 15.80]. The hindsight rule has the same aggregate success. The 9.79-point difference between separate and pooled coverage readers warns against attributing all lost performance to the retained records. Even the best feasible action on each factual outcome table leaves only 3.51 points over streaming. This blocks qualification independent of how closely the bounded reference approximates an optimal policy. With feedback, full history beats recent by 10.59 points [9.62, 11.56], below the 15-point target.

The extra diagnostic using the three highest-motion windows scored 86.15%. It reads the full history and can locate all three events. It is excluded from the bounded comparisons. Fitted classification accuracy increased from 38.89% to 95.83% for center of gravity and from 49.31% to 73.61% for inertia with full history versus recent. These separate supervised probes measure decodability. [Fitted controls](multi_decisions.json) · [Control and feedback results](multi_controls.json) · [Reader plan](multi_reader_plan.json)

### Does a second hidden property actually affect the decision?

Changing inertia changes final yaw by 7.33° on average across the same candidate actions. Yet at ±8° the best controller told only the center of gravity already gains 39.896 points. Also revealing inertia gains just 0.017 points [0.000, 0.052]. This is the change in optimal expected success at fixed recent context under a uniform hidden intervention, averaged across recent observations. Different physical outcomes can share a successful action.

An exploratory [precision sensitivity check](sensitivity_plan.json) rescored identical rollouts at every listed tolerance with no model fitting. The realized predictions above stay tied to the original ±8° criterion.

| Tolerance | State-specific maximum | Best common action | Added value of inertia given center of gravity, pp |
|---|---:|---:|---:|
| ±2° | 53.25% | 26.16% | 9.15 |
| ±4° | 75.49% | 34.65% | 8.68 |
| ±6° | 86.55% | 46.53% | 0.19 |
| ±8° | 86.65% | 46.74% | 0.017 |
| ±10° | 86.67% | 50.68% | 0.017 |
| ±12° | 87.53% | 54.38% | 0.00 |

For nonzero goals only, the ±4° margin for inertia is 10.85 points [10.22, 11.50]. If optimizing mean absolute error directly, knowing inertia in addition to center of gravity reduces that error by 1.00° across all goals. This motivated testing higher precision in the next development pilot. [Sensitivity table with uncertainty](sensitivity.json)

The three-probe generator ran in Torch jobs 26368011 (smoke) and 26368018 (30,720 candidate trajectories, 983,040 execution steps). Job 26368235 produced the fitted reader predictions, then stopped on a missing argument in the shared-reader stage. Job 26368824 verified the saved decisions against the original fitted scores and completed the shared and feedback controls with 2,386 unique action-goal replays, 76,352 steps and 1,544 early withdrawals. Jobs 26368542 and 26368722 measured partial state value and precision sensitivity. The corresponding launcher stages are multi --smoke, multi, score-multi, marginal and sensitivity.

[Generator](../../scripts/evaluate/physical_qualification_multi.py) · [Readers](../../scripts/evaluate/physical_qualification_multi_score.py) · [Value decomposition](../../scripts/evaluate/physical_qualification_marginal.py) · [Sensitivity](../../scripts/evaluate/physical_qualification_sensitivity.py)
### What remains after a stronger baseline audit?

[Torch job 26369552](audit.json) rechecked all recorded decisions and included both separately fitted and shared-reader simple alternatives when looking for the strongest simple open-loop policy. These post-hoc intervals use the same independent family resampling and condition on the chosen comparator. They do not adjust for selecting it on development data.

| Task | Strongest simple | Causal recovery, 95% interval | Causal minus simple, pp | Factual ceiling minus simple, pp |
|---|---|---:|---:|---:|
| Original v4 | Separately fitted 0/19 pair | 82.0% [65.7, 96.7] | −5.14 [−8.47, −2.29] | +8.26 [3.61, 13.54] |
| Three interactions | Streaming, 64 bytes | 61.6% [50.2, 73.4] | −11.94 [−15.80, −7.88] | +3.51 [1.56, 5.73] |

Both recovery intervals include 70%. The original v4 ceiling interval also includes the required 10-point margin. The development sample gives a clear stop decision under the point-estimate rules, with less certainty about population headroom in original v4. The three-interaction sample gives stronger evidence against useful headroom. Full history improves over the streaming summary by only 0.52 points [−0.45, 1.67] in that sample.

The [audit](../../scripts/evaluate/physical_qualification_audit.py) also refit four standalone readers per task on one CPU core, saving all 24 checkpoints and SHA-256 values under the run's scratch checkpoints directory. Refit times per model range from 0.61 to 0.85 s for v4 and 1.39 to 2.01 s for the three-probe task. Median forward times across five repetitions were 7.9–8.6 ms per batch of 96 v4 queries and 11.5–13.3 ms per batch of 192 three-probe queries. These timings exclude feature production and simulation. The aggregate JSON lists feature times separately. One forward predicts all 16 actions for five goals at once. A seed therefore scores 7,680 action-goal pairs in v4 and 15,360 in the extension. Neither task uses a pretrained controller, teacher, learned selector or selector updates. Frozen I-JEPA features occur only in the original class diagnostic.

## Two-station late-target pilot

The [predeclared pilot](stations_plan.json) uses the existing development trajectories to isolate competing evidence. The controller observes the full prefix of one stationary simulator, then a different object's prefix in a second simulator. Each simulator pauses before its final four recent observations while inactive. After both write windows close, the controller learns which station to manipulate, receives only its four recent observations and commands, and chooses one of the same 16 pushes. The five target rotations are unchanged. The primary tolerance is ±4° because the preceding sensitivity check found that inertia could change decisions at that precision.

The unit of analysis is a pair of adjacent independent families within a split. There are 64 training pairs and 16 development pairs. All 36 combinations of hidden properties, two possible target stations and five rotations get equal weight. Each policy uses station-local observations or a predetermined allocation, so averaging the unused station's six alternatives cancels exactly. Repeated combinations add no independent evidence. A test verifies this factorization against explicit enumeration. This is an offline composite replay. The two objects never collide or influence one another. The change from the earlier task combines precision with the number of stations, so no before–after difference identifies a pure object-count effect.

A station-balanced policy stores one six-float record per object. Paired alternatives can allocate both records to one station, leaving the other empty. Records cost 48 bytes total, leaving 16 bytes for clocks, scores or a random state. Both 64-byte running controls have fixed addresses per station and no extra cross-station state. One stores eight float32 values per station, the other sixteen float16 values with scaled products. The GRU has eight float32 hidden values per station. Each stationary stream has its own current observations during processing. The final read sees only the chosen station’s old record or summary and its permitted recent context.

A training-only split of 48/16 paired families chooses a global allocation rule or a station- and goal-specific rule among 18 policies. A common tree reader sees slots and availability masks. The first rule must be shared across all targets for each training seed. The second may use target identity and angle while writing. Because the candidate menu includes simple policies, a selected simple rule can never beat the same rule in the comparison set. The causal score is evidence of feasibility only. A stronger test for limited headroom compares the best measured simple policy with a separate upper bound, the best action on each factual outcome table.

[Station evaluator](../../scripts/evaluate/physical_qualification_stations.py)
The [station F1 result](stations_f1.json) passes both development checks. On the matched uniform intervention, optimal common and state-specific success are 34.65% and 75.49%, a 40.83-point gap [40.38, 41.27]. On factual development histories, recent scores 33.19% and full 67.33%, a 34.13-point gain [31.88, 36.46]. The corresponding upper bound on factual open-loop success is 74.79% [73.85, 75.73]. Thus on this sample any legal simple control scoring above 64.79% rules out a 10-point improvement by any selector with the same action set.
All three seeds chose time coverage, keeping one record per station. Its 47.47% success recovers just 41.8% of the gain. The half-precision running estimate achieved 65.56% [63.47, 67.53]. It retained both stations' aggregate physical responses within 64 bytes, achieving 64.93% on station A and 66.18% on station B. Even without zero-degree goals, its success was 58.68%, versus 60.94% full history, 43.58% causal and 32.07% recent. Mean angular errors were 6.80°, 6.63°, 11.98° and 15.53°, respectively. Rescoring exactly these ±4° choices at ±8° gives 77.19%, 78.02%, 60.14% and 45.42%. Those secondary results do not refit a reader.

Granting early knowledge of the goal to the fitted policy yielded 44.97%, a loss of 2.50 points [1.53, 3.54] relative to the causal reference. An optimal informed policy can always ignore the goal, so this reversal exposes the limitations of the estimate. The informed rule chooses separately on each station and angle using only 16 inner training pairs, then the pooled reader is refit. The resulting policy can generalize worse than one shared rule. This comparison cannot establish that goal information is harmful.

The causal reference trailed the best simple control by 18.09 points [14.86, 21.28]. Even a selector choosing the best physical action in every factual case could gain only 9.24 points [7.29, 11.32] over the running control on these families. That interval crosses 10. The test fails on its predeclared development estimates while remaining inconclusive about the population upper bound. [Open-loop results, timings and per-seed details](stations_open.json)
### Feedback, uncertainty and numerical checks

| Two-station control | Open loop | Matched visual feedback |
|---|---:|---:|
| Recent | 33.19% | 64.55% |
| Empty | 33.19% | 64.44% |
| Full history | 67.33% | 71.49% |
| Causal / time coverage | 47.47% | 66.25% |
| Informed before writing | 44.97% | 65.83% |
| Global FIFO | 33.65% | 64.44% |
| Fixed first record per object | 44.41% | 65.56% |
| Random per object | 43.02% | 65.62% |
| Maximal visible motion per object | 43.40% | 65.03% |
| GRU | 33.96% | 64.86% |
| Eight float32 values per object | 60.97% | 68.78% |
| Sixteen float16 values per object | 65.56% | 70.52% |

Stopping within 2° or on crossing the target cuts the full-history gain to 6.94 points [5.97, 7.95]. This comparison uses 2,705 distinct action-goal replays, 86,560 command steps and 1,412 early withdrawals. [Feedback and all controls](stations.json)

The paired 95% interval for open-loop recovery is [35.28%, 48.45%], well below the 70% threshold. Torch job 26369555 passed all five software tests. After an initial 8-core request remained pending, the smaller 2-core job 26369820 completed in 10 min 11 s. Job 26369883 independently checked the saved action choices and intervals in 20 s. Launcher stages are test, audit, stations and verify. [Verification output](verification.json) · [Verification code](../../scripts/evaluate/physical_qualification_verify.py)

All primary and strongest-control decisions were reproduced in the one-core recheck of v4 and the three-interaction task. In the secondary three-interaction fixed-time model, seed 43, three of 960 argmax decisions changed and two success flags changed. The largest difference in predicted scores was 2.22 × 10⁻¹⁶. Treating values within 10⁻¹² of the maximum as tied and taking the lowest index resolved all three discrepancies. The original recorded outcomes are preserved, including this numerical sensitivity.

### Decision

The tested tasks require useful hidden physical information, exhibit observable interaction evidence, allow delayed goals and permit simulator-state interventions. Only the extensions test multiple informative events and only the station design directly forces competition between two objects. Action-dependent relevance is supported by goal-specific gaps. Complementary records and the need for adaptive writes are unestablished. Splitting families tests new poses, probe schedules and combinations within a fixed physical parameter grid. No conclusion about extrapolation to unseen parameter values follows.

The main practical bottleneck is persistent low-dimensional physics. Increasing the number of probes, objects and requested precision still leaves a simple summary competitive. The fitted references are too limited to estimate the true value of goal knowledge or the optimal causal policy. No F2 or confirmation run follows from these results. The [proposed mechanical redesign](redesign.md) changes the persistence of evidence and retains the original gate thresholds.
