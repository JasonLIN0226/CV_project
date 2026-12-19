# Physical qualification on development families

[December 14 update with LIBERO and FetchSlide](physical-qualification-20261214.md) covers the Panda arm, surface transfer, contact feedback and two-puck collisions. The original PushT studies follow.

**The initial three PushT designs pass F1 and fail E3.** History helped the fitted planner choose successful pushes. A fixed pair or a small running estimate captured enough of that benefit to rule out the required ten-point lead on the measured open-loop samples. F2, F3 and confirmation remain untested.

| Development design | State gain ≥15 pp | Full over recent ≥15 pp | Causal recovery ≥70% | Causal over strongest simple ≥10 pp | No shared optimal push |
|---|---:|---:|---:|---:|---:|
| Original v4, 32 families | 40.00 | 31.60 | 82.0% | −5.14 | 60.00% |
| Three interactions, 32 families | 39.91 | 32.50 | 61.6% | −11.94 | 60.00% |
| Two stations, 16 family pairs | 40.83 | 34.13 | 41.8% | −18.09 | 92.71% |

[Torch audit 26431068](physical_26431068.json) contains all paired 95% intervals and source hashes. State gain uses a uniform hidden intervention at matched recent images and commands. Observable history gain uses separately fitted policies on natural development trajectories. The causal and informed references optimize over small menus of irreversible rules. Neither represents a globally optimal policy. Coverage of the matched interventions was complete. The two-station design pairs existing three-interaction logs at a tighter angular tolerance, so these pilots share evidence.

**Added F1 check.** At ±4° the two-station task had no common optimum across all six physical alternatives in **890 of 960** context–goal cases, 92.71% [89.90%, 95.21%]. The [audit](../../scripts/aggregate_results/physical_roadmap.py) intersected the optimal subsets of all 16 candidate pushes, including ties. It reproduced both the archived state gain and the factual ceiling from the branch tables. It used 20,000 resamples of the 16 independent pairs, retaining both stations, all siblings and all goals together. The original and three-interaction tasks already reported this check at ±8°. The [launcher](../../torch/physical_roadmap.sbatch) reads development outcomes only.

## Why these tasks stop

| Task | Strongest simple policy | Factual ceiling minus policy, pp [95%] | Full over recent with matched visual feedback, pp [95%] |
|---|---|---:|---:|
| v4 | Known probe times 0 and 19 | 8.26 [3.61, 13.54] | 10.21 [8.13, 12.29] |
| Three interactions | 64-byte response estimate | 3.51 [1.56, 5.73] | 10.59 [9.62, 11.56] |
| Two stations | 32 bytes per station, half precision | 9.24 [7.29, 11.32] | 6.94 [5.97, 7.95] |

The [development criteria](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) apply to point estimates. Two ceiling intervals include ten points, leaving population headroom unresolved. The ceiling gives each factual case its best open-loop action in hindsight. It cannot bound success after changing the controller. The feedback comparison uses an identical stop-and-retract rule for every method. Contact, coverage, FIFO, random, compact GRU, fixed-time, streaming, recent and full-history controls, matched state probes, command budgets, timing and per-seed results appear in the [physical report](../physical_qualification_20261212/README.md). Its geometry-based policies use RGB and actions. The projected I-JEPA probe remained weak. These results establish no pretrained visual retention advantage.

The [slider extension](../physical_qualification_slider_20261212/README.md) failed before decision testing. The [resolution test](../physical_qualification_resolution_20261212/README.md) still found 22.27 px of nominally locked travel at 0.5 ms against a 0.5 px limit. The [Panda replication](../door_replication_20261212/README.md) found 53/64 successes for full history and 54/64 for feedback. The [household study](../room_feedback_20261211/README.md) reproduced full-history predictions with a 15-byte site summary. These are useful controls and provide no qualified replacement for F2.

## E4 · Competing objects and early requests

**Four stations still leave little room for a selector. Eight stations expose a dependence on the allowed model calls.** The [prespecified screen](physical_e4_protocol.md) reuses the same continuous three-push traces and late goals, under a total 64-byte budget. With the target station announced early, a 32-byte response for that station scores 65.56% at every size. With the target hidden until the end, the controller divides its budget among the objects. All controllers learn which action to choose from training outcomes and use fixed storage rules. None is a learned selector.

| Stations | Independent groups | Distractor pushes | Late target, best measured single-call response | Factual ceiling minus response, pp [95%] | Late-target lookup, calls / peak bytes |
|---|---:|---:|---:|---:|---:|
| 1 | 32 | 0 | 65.90% | 8.89 [6.91, 11.18] | 1 / 35 |
| 2 | 16 | 3 | 65.90% | 8.89 [6.77, 11.15] | 2 / 38 |
| 4 | 8 | 9 | 65.90% | 8.89 [6.46, 11.22] | 4 / 44 |
| 8 | 4 | 21 | 61.46% | 13.33 [10.07, 16.74] | 8 / 56 |

The same 16-value uint8 response fits up to four stations. At four stations early disclosure with a larger float16 response changes success by −0.35 points [−0.83, +0.17] versus that control. At eight stations only eight bytes each remain. Eight uint8 values achieve 61.46%, while sixteen 4-bit values achieve 46.42%. The early 32-byte control gains 4.10 points [2.43, 6.77] over the former. This measures the storage allocation enabled by early disclosure together with a different representation and fitted model. No single-call causal selector has demonstrated the ten-point lead here. Four independent groups offer very little evidence about generalization.

**A task-specific shortcut survives all four sizes.** Predict the best push for each possible angle immediately after exploring a station and save the five four-bit action IDs in three bytes. This lookup scores 66.42%, leaving 8.37 points to the 74.79% factual ceiling. It assumes the five-goal menu and 16 candidate IDs are known in advance. It costs one model call per explored station, a transient 640-byte output and a 32-byte active response in addition to the packed records. Fixed addresses and public station order require no extra persistent keys. The response-only controls call the model once at decision time. The lookup cannot exclude gains under a stricter one-call limit.

The identical point scores across feasible sizes follow from reusing the same station-local policies and weighting each possible target equally. Only the storage limit, grouping and number of irrelevant histories change. The distractor pushes act on other paused objects. These data cannot measure interference from overlapping contacts within an object. The pilot does not establish population bounds or replace the original E3 gates.

[Torch 26431896, all formats and intervals](e4_26431896.json) · [Computation and checks](../../scripts/evaluate/physical_roadmap_e4.py) · [Launcher](../../torch/physical_roadmap_e4.sbatch). The run checked the 32-byte response against its original implementation, reproduced the two-station F1 estimates, and validated lossless action packing. Affine scales and offsets use training prefixes only. State rounding occurs at every transition. Quantizer constants belong to shared model parameters, with sizes given in the result file.

**Untested.** E4 covered a subset of difficulty changes. The original screen did not vary the total byte cap or hidden parameter values. The December 13 studies below address these questions. Historical delay and the need for complementary records remain open. Further redesign belongs on development data. The [execution order](../../docs/context-retention-for-pretrained-world-models.md#decisions-after-exploration) retains failed designs as controls. The matched forecast-versus-regret selector comparison, secondary ranking objective, and independent closed-loop confirmation require a qualified task. No confirmation outcomes were accessed.

## December 13 update · What does the planner do with history?

Two further development screens passed the state and fitted history checks. Both missed the threshold for qualifying an additional selector study.

| Decision | Recent | Full | Streaming | What limited the claim |
|---|---:|---:|---:|---|
| [Mirrored pushes for relative rotation](../physical_relative_20261213/README.md) | 18.01% | 55.46% | 53.53% | The train-selected causal rule kept one transition per object and reached 23.78%. The compact summary integrates information across contacts. |
| Relative rotation with the same visual correction for all policies | 74.91% | 84.06% | 82.65% | Allowing corrective action cut the full-history advantage to 9.16 points. |
| [Mass distribution and friction, oblique pushes](../physical_friction_20261213/README.md) | 50.90% | 77.99% | 78.33% | Even a perfect choice from the menu reached only 86.46%. The observed 8.13-point ceiling gap falls below the ten-point criterion. |

**Information about dynamics and value for action can diverge.** For equal prior weights on two friction values with center of gravity and geometry fixed, consider the sets of optimal pushes at each friction value. For binary success, the common-action penalty is exactly zero if the sets intersect, including a tie at zero. If they are disjoint, each state has a successful push and no push succeeds in both. Knowing friction yields a gain of one half. Consequently the average value of friction is half the frequency of disjoint optimal sets. In the [raw intervention audit](../physical_friction_20261213/diagnostic.md) only five of 2,880 decisions had disjoint sets even though friction changed the success of 4,850 individual actions. These are controlled simulator interventions at known geometry and mass distribution.

The compact summaries depend on geometric features and applied commands. They are deployable, domain-specific control policies. The experiments use fitted action-outcome models and do not show that a pretrained visual model achieves the same performance. The [E4 shift study](../physical_transfer_20261213/results.md) reproduced all 11,520 nominal development choices before transferring frozen controls to new scenes and held-out mass values. With intermediate center of gravity, the fitted full-history advantage over recent fell from 24.22 to 0.42 points despite a 99.84% success ceiling. With more extreme mass it reversed to −6.30 points. Those contrasts use paired scene seeds and different physical trajectories.

**The learned action response mattered.** In a separate [supervised diagnostic](../physical_transfer_20261213/diagnosis.md), an original-physics classifier identified the heavier side 79.95% of the time for intermediate masses. Replacing only the action-success lookup raised success from 19.64% to 87.34%. Replacing the classifier as well added just 0.16 points [−4.69, 5.00]. Averaging uniformly over tied actions retained a 65.69-point gain from replacing the lookup. This is a supervised adaptation to a known regime on a smaller training set. It identifies a failure mode and does not demonstrate zero-shot generalization. After matched refits the full model and compact summary remained within one point for both mass shifts.

## Contact restitution

[The sixth PushT screen](../physical_restitution_20261213/README.md) passed F1 and stopped at E3. With 16 oblique pushes, history improved task success by 23.30 percentage points [19.90, 26.39] over recent observations. The 64-byte running response scored 84.24%. Even selecting the best available push in hindsight added only 2.43 points [0.63, 4.65]. After fixing center of gravity, restitution changed 24 of 46,080 action–goal results, and a shared optimum survived in all 2,880 paired decisions. The zero-damping-coefficient PushT configuration transfers little lasting motion from bounce. This screen cannot determine what would happen under a different damping coefficient.

## E4 · Total byte budget

[The one-call two-station study](../physical_budget_20261213/README.md) varies persistent storage with the physical actions fixed. A 32-byte summary reached 65.90% against a perfect factual ceiling of 74.79%. This precludes a ten-point selector advantage for the 48-, 96- and 192-byte caps on the same table. At 24 bytes the strongest initially tested summary left 11.22 points [8.47, 14.10]. Selecting twelve one-byte statistics per station using only the training families reduced the remaining gap to 9.31 points [7.08, 11.56]. The summaries assume both poses in the incoming transition are available to the writer. All four caps fail the sample threshold, with population uncertainty remaining.

**A late request can make the storage format decisive.** With one record addressed to one station, require the other station to use its original recent-only action. Even if the writer could inspect every outcome before allocating the record and choose perfectly at the served station, its [average success could reach at most 61.76%](../physical_budget_20261213/README.md#why-storing-one-station-can-lose-even-with-perfect-action-choice). The training-selected response summary kept 12 bytes for each station and exceeded that bound by 3.73 points [1.51, 5.97]. The bound assumes one address across all possible later requests. A different fallback or joint code is outside its scope.

## E4 · Accuracy during memory updates

[Eight stations under a single 64-byte cap](../physical_packing_20261213/README.md) exposed the cost of rounding small updates. Keeping eight bits per statistic while observing the active object, then storing three bits, achieved 63.23% success. Storing the same three bits throughout achieved 39.10%. The paired difference was +24.13 points [20.35, 27.92]. Both ended with six bytes per object. Peak storage differed by 16 bytes. An upper bound for two object-specific records with the archived recent-only fallback was 51.60%, even granting perfect access to outcomes before allocating the records. This limit depends on the fallback and forbids cross-object decoding. Only four independent groups underpin the intervals. The best one-call summary still leaves 11.56 points to the factual ceiling. E3 remains open for more general memory codes.

## E4 · How early can memory stop updating?

On the [one-station development task](../physical_age_20261213/README.md), stopping the response estimate 80 historical transitions early changed the action 24.13% of the time. Success changed by −1.98 percentage points [−4.17, +0.17] compared with continuing to update. Earlier interactions still supplied useful information. That estimate outperformed keeping only the initial pose by 18.13 points [13.82, 22.26]. This varies access to history with a known stopping time. It does not independently vary physical delay.
