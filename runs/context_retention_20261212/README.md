# Context retention • December 19 research milestone

**Target** A reproducible result with a falsifiable claim, uncertainty, figures and a methods appendix ready for manuscript review by noon on December 19, New York time. The [full protocol](../../docs/context-retention-for-pretrained-world-models.md) remains authoritative. All results below are exploratory unless a locked confirmation report explicitly says otherwise.

The [A–H evidence index](../roadmap_20261212/README.md) tracks the subsequent studies, diagnostic checks and results against trained baselines.

## Does RL fine-tuning beat more supervised training?

**The largest RL advantage comes from the stronger final-only starting selector under mixed feedback.** The [completed B2b PushT crossover](../optimization_crossover_20261212/README.md) tests both objectives from each of the same supervised checkpoints. Final-only feedback gives no clear benefit from switching to RL. Under mixed feedback, continued supervision sacrifices more final accuracy for better early forecasts. With a final-only start, DP reduces final MSE versus CE by 0.15041 on clean sequences and 0.07128 with distractors. Most of this gap comes from preserving the starting accuracy.

With distractors and a final-only start, DP also reduces the 50/50 combined error versus CE by 0.01005 [0.00195, 0.01796] and versus the unchanged start by 0.02168 [0.01391, 0.02971]. This is the only mixed-feedback cell with a clear combined advantage over both controls. The [repeatability audit](../optimization_crossover_20261212/repeatability.md) shows that the earlier clean mixed-start result below is unstable. The [primary analysis](../optimization_crossover_20261212/cross_both_omit.md) and [sensitivity analysis](../optimization_crossover_20261212/cross_both.md) cover the full development grid.

**Household tasks.** [AI2-THOR results](../room_supervised_continue_20261212/README.md) compare final-query training from the identical archived supervised selector B0, with the reader frozen. Both arms use 360 more updates, 3,801,600 three-way choices scored and 291.78 billion selector linear MACs. Mean training times were 8.03 s for DP and 6.22 s for continued cross-entropy (CE). These are development-room replays with paired 95% intervals over five kitchens.

| Task | B0 | Continued CE | Exact DP | DP − CE, success points [95%] |
|---|---:|---:|---:|---:|
| Cabinets and drawers | 63.66% | 63.33% | 58.75% | −4.58 [−7.08, −1.94] |
| Switches and appliances | 51.85% | 51.57% | 52.78% | +1.20 [−0.37, +3.61] |

On cabinets, all three methods retained a view of the requested site on 66.67% of queries. DP's final Brier error still increased by 0.02767 [0.00377, 0.06074] against matched CE. Site coverage alone misses differences in which views survive. Mixed feedback gave the same direction on both tasks. The original smaller CE batches gave a less precise cabinet contrast of −3.98 points [−7.87, +1.94].

**What changes when the deployed policy samples its decisions?** A [post-hoc rescore](../room_supervised_continue_20261212/stochastic.md) integrates every deletion sequence at temperature 1 on the same frozen checkpoints. The switch success gap becomes +1.69 points [+0.50, +2.88]. On cabinets it becomes +2.40 [−0.28, +4.40], largely because CE drops from 63.33% greedy to 57.10% sampled. DP still has worse cabinet Brier error under sampling. A relative advantage over a sampling baseline does not establish an advantage over its best deployment rule.

**PushT interim.** On [clean PushT with two frozen readers](../optimization_continue_20261212/interim_terminal_v5b.md), the greedy MSE difference was −0.00009 [−0.00217, +0.00198] over 32 families. Both methods retained the cue on every greedy trajectory. With temperature-1 sampling, the same contrast was −0.17283 [−0.21280, −0.13154]. Lowering the sampling temperature to 0.3 removed the apparent advantage, +0.00093 [−0.00264, +0.00476]. This is consistent with changing how decisively the policy selects a memory without improving its top choice. The [PushT design](../optimization_continue_20261212/protocol.md) matches selector linear MACs, with different native update counts. See the [run record](../optimization_continue_20261212/README.md) for coverage and the reconstruction exception.

The [final-query distractor comparison](../optimization_continue_20261212/interim_both_omit.md) also remains inconclusive at +0.00342 [−0.00306, +0.01087]. One of six supervised checkpoint replays failed the exact weight check. Both arms for that pair are excluded, and its rebuilt sensitivity comparison is separate.

**Mixed pretraining followed by mixed feedback.** [Two world models × three selectors](../optimization_continue_20261212/interim_dense.md) per rendering, with both arms initialized from the corresponding mixed-feedback B0. The table gives greedy DP minus continued CE, paired over 32 development families. Negative MSE changes favor DP. Mixed loss is half the final loss plus half the mean early loss.

| Rendering | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue retention change |
|---|---:|---:|---:|---:|
| Clean | −0.01430 [−0.02643, −0.00213] | +0.00498 [−0.01031, +0.02008] | −0.00466 [−0.01058, +0.00087] | +5.21 points |
| Distractors | −0.02777 [−0.04094, −0.01576] | +0.01115 [+0.00115, +0.02163] | −0.00831 [−0.01264, −0.00390] | +8.33 points |

The distractor result also improves final MSE versus the unchanged B0 by 0.01922 [0.00650, 0.03267]. The clean improvement versus B0 remains uncertain. More cue retention coincides with better late forecasts and worse early forecasts. The different feedback schedules start from different B0 checkpoints. This comparison cannot isolate the effect of changing the fine-tuning schedule alone. The two-reader analysis is exploratory, and no controller was evaluated on PushT.

**Parallel reader study.** [All four ordinary RGB readers](../room_reader_quality_matched_20261212/README.md) are complete. With random starts, none of the eight observed-outcome versus full-prefix imitation success intervals excludes zero. With a common supervised start on cabinets, the observed-outcome policy trailed imitation by 4.17 points with the original reader and by 0.79 after training-only probability calibration. The gap narrowed by **3.38 points [0.42, 5.88]** when only the training scores changed. Rescoring the original paths with the calibrated reader changed the gap by 0.00 points. This isolates a training effect in these five rooms. Calibration improved probability accuracy without establishing a success advantage for outcome supervision. [Design and controls](../room_reader_quality_matched_20261212/protocol.md)

## How does our selector compare with other learned selectors?

Count a competitor as learned when its **retention decisions** were fitted from data. Keep fixed rules as diagnostic controls. A learned reader with a fixed retention rule can test whether the task needs adaptive memory. It cannot establish superiority over another trained selector. The [experiment protocol](../../docs/context-retention-for-pretrained-world-models.md#fair-comparisons) separates comparisons of learning rules from comparisons of entire methods.

**Household restoration.** We compared three ways to train the same two-view selector. Full-prefix imitation changes the loss target while keeping exact DP. REINFORCE keeps the measured outcomes and uses sampled policy gradients. Within a schedule, all three share the initialization, reader, ordered data, 360 updates and 3,801,600 scored candidate sets. The earlier supervised selector has a separate schedule. These are replays of physical transitions in five development kitchens. [Design and checks](../room_learned_comparison_20261212/protocol.md)

**Primary comparison with a frozen RGB reader and mixed feedback.** [Restoration success](../room_learned_comparison_20261212/README.md) averages all three seeds across the same five development kitchens. The three matched arms start from the same random weights.

| Task | Our exact DP | Full-prefix imitation | REINFORCE | Earlier supervised selector |
|---|---:|---:|---:|---:|
| Cabinets and drawers | 60.28% | 60.83% | 60.37% | 61.71% |
| Switches and appliances | 52.78% | 52.04% | 52.69% | 52.13% |

Exact DP ranked first on switches by 0.09 percentage points over REINFORCE, with a paired 95% interval of [0.00, +0.28]. All six primary differences between DP and the other selectors include zero in their intervals. These results give no clear advantage over the learned alternatives.

**Secondary comparison from the same supervised checkpoint.** With extra calibration images and final-only feedback, exact DP led on switches at 61.48% versus 60.56% for REINFORCE, 59.35% for the earlier supervised policy trained with calibrated costs and 57.59% for imitation. The paired lead over REINFORCE was +0.93 points [0.00, +2.41]. Just one seed contributed the lead, and three of five rooms tied. On cabinets, exact DP scored 74.86%, behind REINFORCE at 75.05% and the earlier supervised policy at 75.09%. [All feedback schedules and readers](../room_learned_comparison_20261212/warm/README.md) · [Seed and room results](../room_learned_comparison_20261212/warm/summary.json)

The target comparison changes direction on cabinets. From that same supervised start with final feedback, exact DP trailed imitation by 4.17 points with the ordinary RGB reader [−6.81, −1.67] and led by 4.54 points with calibration [+0.65, +8.43]. The [paired change](../room_learned_comparison_20261212/reader_effect.md) was +8.70 points [+3.47, +13.75]. Both training costs and final scoring use the specified reader. The extra reference images are privileged. This analysis was prompted by the observed results and needs independent verification.

**PushT prediction.** On the two available original reader and selector seed pairs (17, 17) and (29, 29), our terminal warm-started exact DP has lower MSE than trained auxiliary attention, both online FrameMorrow variants and the two-slot recurrent compressor. [Paired comparisons](../pusht_learned_comparison_20261212/interim/README.md) use 32 development families and mean +6 and +12 MSE. The third pair is required for the complete analysis. These forecasts do not measure robot success.

| Trained method | Clean | Distractors |
|---|---:|---:|
| Warm-started exact DP | 0.42157 | 0.38678 |
| Its supervised starting policy | 0.41996 | 0.38554 |
| Full-forecast imitation, L2M-style target | 0.41401 | 0.38867 |
| PaFu-KV, write-once | 0.41985 | 0.38239 |

All paired 95% intervals for DP versus the three other rows span zero. These policies share the deployed predictor, forecast queries and memory budget. Training compute differs. The separate [SPACE comparison](../space_pusht_20261212/first.md) gives SPACE access to a future action plan when choosing deletions.

## Parallel experiments and separate comparisons

Independent studies run concurrently. The order below describes how to interpret the evidence. Within each matched experiment, fit or verify the shared reference before training dependent arms.

1. **Compare retention policies first (B).** For each PushT variant and reader seed, use the original frozen mixed-memory predictor and its preprocessing for every policy. Hold the recent four frames, two historical slots, action plan, evaluation families and forecast horizons fixed. The original reader was trained with some marker-selected memories. This comparison measures selection given an existing ability to read history.
2. **Keep acquisition separate (A).** The annotation-free readers and the two-slot transfer from A6 test whether another reader can acquire and use that capability. Their scores belong in the acquisition analysis. A failure to read an informative pair limits what this comparison says about selection.
3. **Isolate coadaptation (C).** Within C, start from the same reader and selector. Compare the frozen reference, equal extra training on fixed-policy histories and equal extra training on selector-generated histories. Score identical retained inputs first, then each system's own selections. Report the separate joint-gradient experiment against its own matched controls.

The recorded predictor hashes agree for both variants and all three reader seeds across the [PaFu-KV and L2M-style baselines](../pusht_baselines_20261204/README.md), [matched target comparison](../matched_targets_20261210/README.md), [exact DP](../pusht_exact_dp_all_clocks/README.md) and [B warm starts](../optimization_pusht_20261212/protocol.md). Use the same horizon definition for each contrast. The baseline panel highlights +12, while B averages +6 and +12.

**Separate reader diagnostic.** The [eight-condition study](../pusht_reader_isolation_20261212/README.md) varies ordinary versus sibling-weighted preprocessing, random versus explicit cue-pair exposure on one quarter of updates, and integrated versus residual training. It supplies the same memory pairs to every trained reader at evaluation and trains no selector. The last factor changes width and training stages alongside the architecture. The privileged arms are excluded from annotation-free claims.

## Workstreams and evidence

| Workstream | Current evidence and open question | Details |
|---|---|---|
| Theory | The proofs isolate when a future cost reaches a decision, when stochastic training transfers to greedy selection, and when more information changes the best action. None implies success empirically. | [PDF](../../output/pdf/budgeted-memory-world-models-theory-information-credit-control.pdf) · [Source](../../docs/budgeted-memory-world-models-theory-expanded.tex) |
| A + C, Motion | With nine reader–selector pairs, learned selection improves visual error against FIFO, but its comparison with recent-only is inconclusive and position error worsens. Training on a mixture of fixed policies beats using the selector’s own contexts on all nine pairs. | [Report](../acquisition_motion_20261212/README.md) · [Adaptation](../acquisition_motion_20261212/C.md) · [Further controls](../acquisition_motion_20261212/extensions.md) · [Claim limits](../acquisition_motion_20261212/manuscript.md) |
| A + C, PushT | The sparse reader barely distinguishes pairs. With the full-history-trained reader frozen, refitting the selector beats all five simple rules at the terminal query with distractors. Max-distance wins on clean inputs. | [Results](../acquisition_pusht_20261212/results.md) · [Adaptation](../acquisition_pusht_20261212/round_results.md) · [Signal analysis](../acquisition_pusht_20261212/signal_protocol.md) · [Transfer](../acquisition_transfer_20261212/results.md) · [Jobs](../acquisition_pusht_20261212/jobs.md) |
| B, PushT | Protecting the final cue increases mixed retention value at the full horizon in both renderings. The stricter sign-reversal criterion passes only with distractors on the development panel. | [Study and checks](../optimization_pusht_20261212/README.md) · [Training panel](../optimization_pusht_20261212/survival.md) · [Development panel](../optimization_pusht_20261212/survival_development.md) · [Slurm ledger](../optimization_pusht_20261212/jobs.json) |
| E + F1, unmarked physics | History changes decisions. The original, three-probe and two-station tasks all fail the development criteria for adaptive retention. Preserve them as controls. F2 and F3 remain conditional. | [Qualification](../physical_qualification_20261212/README.md) · [Two-station design](../physical_qualification_20261212/stations_plan.json) |
| A, independent model | On clean PushT, the adapted LeWM beats the untouched predictor. The empty adapter achieves nearly the same gain. No clear advantage over masking or FIFO. The distractor variant failed the ordinary-step preflight. | [Native check](../independent_lewm_20261212/README.md) · [Interface audit](../independent_lewm_20261212/interface.md) · [Acquisition design](../independent_lewm_20261212/acquisition_plan.md) · [Results](../independent_lewm_20261212/acquisition.md) |

## Robotics development checks on December 12

[Torch submissions, controls and recovery](robotics_jobs.md)

| Test | What it measures | Evidence |
|---|---|---|
| PushT, 36 new pushes and nine isolated checks | Does a moving payload behave physically when the timestep is refined? The rigid reference passes. At 0.5 ms the nominal lock still slips 22.27 px against a 0.5 px limit. The movable-payload design fails qualification. | [Numerical checks](../physical_qualification_resolution_20261212/README.md) |
| AI2-THOR, six fits on recorded transitions | With the original frozen RGB readers and equal random initializations, adding earlier feedback changes success by +0.6 points [−1.8, +2.9] for cabinets and drawers and 0.0 points for switches and appliances. The five development rooms give no clear success gain. | [Direct DP](../room_exact_dp_20261212/README.md) · [Original study](../room_feedback_20261211/README.md) |
| Panda, 64 fresh development trials | After freezing all five policies, full history succeeded 53 times and fixed feedback 54 times. They chose different pulls on 35 trials but had different success outcomes on just five. | [Paired replication](../door_replication_20261212/README.md) |

In the household replay, warm-started mixed DP retained a view of the requested cabinet or drawer on 66.7% of trials, the same rate as its supervised start. Success fell by 3.2 points [−4.7, −1.8] after DP training. Coverage alone cannot explain this result.

### Can the reader interpret the retained views?

The [paired calibration experiment](../room_exact_dp_calibrated_20261212/README.md) uses an extra reference image of each camera pose with all fixtures closed or off. This is a privileged diagnostic. The selector always sees the original RGB features. The comparisons below use fresh initialization, mixed feedback and the same five development kitchens.

| Change in success, percentage points with 95% room interval | Cabinets and drawers | Switches and appliances |
|---|---:|---:|
| Change only the reader at evaluation, preserving every selected view | +11.8 [+3.0, +20.6] | +5.7 [+1.9, +9.6] |
| Also use that reader to train the selector, holding evaluation fixed | +1.6 [−0.5, +3.7] | +0.7 [−5.7, +6.5] |
| Compare the resulting selector with coverage plus confidence using the same calibrated reader | +2.1 [−1.2, +6.1] | −2.8 [−7.6, +0.7] |

The clearest gain comes from interpreting the same views with additional reference information. Using that information to score decisions during training improves requested-site coverage for switches by 4.3 points [+0.2, +8.0]. Its effect on successful restoration remains uncertain. These results do not establish a selector advantage over the coverage rule.

## What is learned from history on PushT?

The [hardware-matched target comparison](../acquisition_imitation_20261212_matched/results.md) found no conclusive advantage of observed-future supervision over full-forecast imitation with the frozen annotation-free A6 reader. The [A6 warm-start study](../acquisition_warm_20261212/protocol.md) varies selector initialization separately, with terminal feedback throughout.

### Which advantages over SPACE are established?

The [matched SPACE study](../space_pusht_20261212/README.md) adds the released override controller, predictive basis and retrieval bank. Our selector needs no forecasts to choose a deletion. SPACE evaluates three candidate forecasts per two-slot update, batched together. Both methods still need a forecast when queried. The simpler write path of the DP selector is an architectural property. Latency and accuracy are empirical comparisons.

On [reader 17](../space_pusht_20261212/first.md) with three selector seeds, warm-started DP reduced terminal forecast MSE by about 30% relative to the adapted SPACE controller in both renderings. The supervised starting checkpoint already achieved similar errors. SPACE overrode reservoir sampling in 23 of 13,716 clean updates and 9 of 13,716 distractor updates. These infrequent overrides and the source-domain thresholds limit attribution. The complete paired estimate requires the remaining B fits.

For recorded streams and a fixed reader, exact DP sums the effects of subsequent stochastic choices under the selector being optimized. This removes sampling variance over those choices conditional on a trajectory. SPACE estimates utility under a fixed follow-up rule before applying a separate online controller. The [Motion continuation control](../motion_v2_continuation_20261210/README.md) actually favored reservoir continuation for terminal MSE. This control rules out claiming a universal performance improvement from exact own-policy credit.

### How much task knowledge do the alternatives require?

The [simulation controls](../physical_qualification_20261212/README.md) separate generic storage rules, deployable engineered policies and privileged diagnostics. Hand-designed timing and motion features encode a prior. A controller that computes them from observable inputs remains a valid competitor. Test transfer on new timing, bodies and physical parameters with frozen methods before claiming generalization. The main open question is whether a reusable learning rule reduces the need for per-task engineering.

The [comparison protocol](../../docs/context-retention-for-pretrained-world-models.md#fair-comparisons) includes a zero-shot multimodal selector with the same write-time information and bounded state. A strong result from that selector would narrow the case for training a new one. The useful comparison is how much accuracy can be achieved at a given per-write cost, including how much target-specific data and computation are required up front. A learned policy with similar accuracy and lower running cost is useful only if the savings justify those costs.

### Can the selector recover from dropping the cue?

On [original frozen reader 17](../optimization_pusht_20261212/first.md), mixed feedback weights the final query and the average of earlier queries equally. Randomly initialized exact DP learned to discard every cue. Giving it additional updates to [match the linear multiply–accumulates](../optimization_pusht_20261212/compute_first.md) spent on supervised initialization and DP left retention at zero. Initializing from the old fixed-survivor selector before optimizing the same exact DP objective changed both the retained frames and the forecasts.

| Mixed feedback, fixed temperature | Clean | Distractors |
|---|---:|---:|
| Terminal cue retention, extended random start → warm start | 0% → 61.5% | 0% → 89.9% |
| Terminal MSE, extended random start → warm start | 0.6224 → 0.5067 | 0.5724 → 0.4061 |
| Paired terminal MSE change, 95% interval | −0.1157 [−0.1593, −0.0713] | −0.1663 [−0.2115, −0.1212] |
| Paired mixed MSE change, 95% interval | −0.0465 [−0.0689, −0.0240] | −0.0528 [−0.0730, −0.0325] |

The [training diagnostic](../optimization_pusht_20261212/nodes_first.md) follows a forced keep of the last cue through subsequent decisions. At epoch 30, the random-start policy removes that cue before the terminal query in both renderings. With a warm start it survives 47% and 63% of the time. This suggests a reason early decisions can receive little credit even when DP computes the exact expectation. These measurements cover 24 training families. The table uses 32 development families and three selector seeds with one reader.

Separately, warm-started DP with temperature annealing lowered terminal MSE relative to the old checkpoint itself by 0.0330 on clean inputs and 0.0358 with distractors. Earlier MSE rose in both cases. With the same warm start and annealing, terminal-only feedback still achieved lower terminal MSE than mixed feedback. The full reader-by-selector grid is a separate check.

### Which objective helps on the original frozen predictor?

The [three-seed comparison](../optimization_pusht_20261212/README.md#matched-objectives-on-the-original-frozen-readers) holds incoming memories and action costs fixed within each condition. When later decisions follow the frozen starting selector and costs include earlier queries, directly minimizing expected cost increases terminal cue retention by 39.9 percentage points on clean inputs and 17.4 points with distractors relative to fitting soft labels. Terminal MSE falls by 0.108 and 0.034, while earlier MSE rises by 0.137 and 0.031. For terminal-only feedback neither terminal difference is conclusive. This isolates how the loss trades earlier against later accuracy on fixed training records. The separate optimization study updates the continuation during training.

### Can a reader exploit useful frames if they are provided?

The [eight-condition reader diagnostic](../pusht_reader_isolation_20261212/results.md) supplies the correct pair at evaluation and measures the reduction in error relative to masking both slots. A larger positive gain means more benefit from correct evidence. No selector participates.

| Change in gain, 95% interval | Clean | Distractors |
|---|---:|---:|
| Replace random pairs with correct pairs on one quarter of training draws | +0.12389 [+0.08831, +0.15803] | +0.07765 [+0.04587, +0.10923] |
| Integrated training regime versus residual adapter | +0.05563 [+0.04022, +0.07096] | +0.05237 [+0.03428, +0.07043] |
| Paired versus ordinary preprocessing | −0.02195 [−0.03557, −0.00895] | −0.01611 [−0.03263, +0.00017] |

Each row averages over the other two factors. The effect of explicit exposure is positive in all four combinations on both renderings. With ordinary preprocessing and random sampling, the residual reader gains less than 0.0001 in both settings, while the integrated reader gains 0.0772 and 0.0440. The integrated regime also changes model width, training stages and parameter count. This qualification limits any claim about architecture alone. The correct pair requires privileged timestamps. Its benefit measures a reader capability and leaves retrieval to a separate test.

### What do the annotation-free fits show?

All six initial annotation-free fits and their paired aggregation completed. These are changes in terminal standardized I-JEPA MSE. A negative change favors the first arm. Intervals resample the 32 reused physical families, retaining siblings and both renderings together, conditional on the three fitted reader and selector pairs. [Full results and costs](../acquisition_pusht_20261212/results.md)

| Comparison | Clean, 95% interval | Distractors, 95% interval |
|---|---:|---:|
| Full history minus recent-only | −0.184550 [−0.229496, −0.135281] | −0.100494 [−0.142042, −0.060250] |
| Full history minus swapped full history | −0.416217 [−0.505672, −0.328929] | −0.302868 [−0.386029, −0.224531] |
| Learned two slots minus recent-only | −0.001363 [−0.004016, +0.001209] | +0.000075 [−0.002931, +0.002849] |
| Learned two slots minus FIFO | −0.000097 [−0.000298, +0.000108] | +0.000035 [−0.000117, +0.000193] |
| Learned two slots minus same reader with slots masked | +0.000125 [−0.000153, +0.000406] | +0.000055 [−0.000211, +0.000321] |

The full-history reader benefits from the correct history at the terminal query. Its error at the earlier control query exceeds that of recent-only in both renderings. The learned two-slot system beats the separately trained empty adapter narrowly. The same reader with its slots masked performs comparably, so the empty-adapter difference alone cannot establish a benefit from retained content.

### How much can a better selector improve this reader?

Fix a reader $r$, the recent context, the observed trajectory $i$ and its future. Let $c_{ir}(M)$ be terminal MSE averaged over +6 and +12 for an eligible pair $M\in\mathcal M_i$. Write $C_r(\pi)=\mathbb E_{i,\pi}c_{ir}(M_i^\pi)$ for empirical risk under a selector, averaging matched seeds as well as episodes. For any two-slot selector $\pi$ and reference selector $b$,

$$
C_r(b)-C_r(\pi)\ \le\ C_r(b)-\mathbb E_i\min_{M\in\mathcal M_i}c_{ir}(M).
$$

Every realized pair costs at least the within-episode minimum. Averaging proves the bound, including for stochastic policies. The minimum uses the observed future, so a causal policy may never attain it. This bound applies to the same offline trajectories, query, representation and reader. It does not bound closed-loop task success.

| Frozen reader at two slots | Rendering | A4 selected pair | Best pair in hindsight | Maximum possible reduction, upper bound |
|---|---|---:|---:|---:|
| A4, sparse training | Clean | 0.614103 | 0.611724 | 0.002379 |
| A4, sparse training | Distractors | 0.561563 | 0.558831 | 0.002732 |
| A6, full-history training | Clean | 0.529812 | 0.366786 | 0.163027 |
| A6, full-history training | Distractors | 0.648987 | 0.343022 | 0.305965 |

The sparse reader leaves less than 0.5% relative improvement even for hindsight selection. Its paired 95% intervals for the absolute bound are [0.002200, 0.002574] on [clean](../acquisition_pusht_20261212/v5b/signal_initial.md) and [0.002552, 0.002920] with [distractors](../acquisition_pusht_20261212/v5c/signal_initial.md). The full-history-trained reader has a larger range and benefits from the correct cue pair relative to a wrong sibling's pair in both renderings. Yet with the original selector it regresses on distractors. [Frozen-reader results](../acquisition_pusht_20261212/round_results.md)

### One useful frame or two?

The [post-fit cue analysis](../acquisition_pusht_20261212/cue_count.md) averages all eligible pairs separately by how many marked frames they contain. The count is privileged and appears only in diagnostics. Errors and bounds are rounded after averaging.

| Two-slot A6 reader | No cue | One cue | Two cues | Original selector kept any cue |
|---|---:|---:|---:|---:|
| Clean | 0.679 | **0.454** | 0.562 | 66.0% |
| Distractors | 0.644 | **0.479** | 0.500 | 0.7% |

With one cue, replacing its image embedding with a different sibling's at the same time increases MSE by 0.463 [0.406, 0.521] on clean scenes and 0.311 [0.266, 0.359] with distractors. Thus the reader uses the content. The two-cue pairs have higher mean error than the one-cue pairs, but the companion frame and age also differ. This comparison cannot identify redundancy as the cause. Maximizing cue count alone would miss the distinction.

### Does the policy learn which frames the frozen reader can use?

The [two-slot transfer](../acquisition_transfer_20261212/results.md) freezes A6, recomputes every feasible pair's observed-future cost and trains a fresh selector under its own exact continuation. The original A4 selector and the new selector both deploy greedily with the same two-slot A6 reader. The [protocol](../acquisition_transfer_20261212/protocol.md) fixes all comparisons on reused development families.

| Refitted selector minus reference, 95% interval | Clean | Distractors |
|---|---:|---:|
| Original selector | +0.001046 [−0.020214, +0.023038] | −0.152732 [−0.185043, −0.121758] |
| Max-distance, the best of five simple rules in both settings | +0.069747 [+0.044464, +0.095096] | −0.064098 [−0.105536, −0.022938] |
| Same reader, slots masked | −0.123756 [−0.157906, −0.092523] | −0.121117 [−0.152730, −0.091123] |
| Same timestamps, content from a different family | −0.149849 [−0.194997, −0.110267] | −0.129016 [−0.171272, −0.090810] |
| Recent-only, terminal query | −0.084608 [−0.115703, −0.054867] | −0.065233 [−0.090236, −0.041327] |
| Recent-only, twenty frames earlier | +0.117999 [+0.093752, +0.143117] | +0.073250 [+0.058920, +0.088823] |

Only the last row uses the earlier query. With distractors, refitting turns a policy whose selected history hurts relative to masking into one that beats every simple rule. On clean inputs both learned policies use content, yet max-distance is better. The earlier-query cost limits the finding to terminal prediction. This comparison holds A6 fixed and leaves open whether the choice of training target accounts for the gain.

The [full-forecast imitation control](../acquisition_imitation_20261212/results.md) keeps the reader, selector, exact DP objective and training schedule fixed while changing the reference target. Observed-future training minus imitation gave −0.01488 [−0.03499, +0.00399] on clean inputs and −0.00132 [−0.01335, +0.01011] with distractors. Both policies beat max-distance with distractors and lost to it on clean inputs. These data give no clear advantage to observed-future supervision. They test one target inspired by Learning-to-Memorize. Imitation uses 2,880 additional dense forecasts per fit. Two pairs differed in GPU and PyTorch version in the [primary run](../acquisition_imitation_20261212/results.md), motivating a [hardware sensitivity check](../acquisition_imitation_20261212_matched/protocol.md).

### What changes when the reader and selector train together?

The [joint update comparison](../acquisition_pusht_20261212/additional_results.md) starts from A4. Both joint arms backpropagate terminal loss through the selector's own memory distribution. The first updates the memory adapter and selector together. The second also updates the recent predictor. C0 continues training the selector alone. The arms share selector updates, but joint training recomputes pair forecasts at each update.

| Terminal MSE difference, lower favors first arm | Clean, 95% interval | Distractors, 95% interval |
|---|---:|---:|
| Joint adapter and selector minus C0 | −0.025120 [−0.046388, −0.005796] | +0.000835 [+0.000570, +0.001100] |
| Joint adapter and selector minus same reader with slots masked | −0.032512 [−0.054219, −0.012858] | −0.000105 [−0.000406, +0.000197] |
| Also update the recent predictor minus joint adapter and selector | +0.000166 [−0.002565, +0.002753] | +0.000550 [−0.000330, +0.001530] |

Joint training improved clean terminal forecasts, with a measurable cost from removing the retained content. With distractors, C0 had slightly lower error and masking was inconclusive. Updating the recent predictor added no clear benefit in either rendering. These results apply to the annotation-free development pipeline. The original frozen predictor remains the reference for retention-only comparisons.

### Does the result transfer to an independently pretrained model?

In the [clean PushT native LeWM study](../independent_lewm_20261212/acquisition.md), the frozen predictor scored 0.038391, the capacity-matched empty adapter 0.018091 and the two-slot selector 0.017910. The selector minus empty contrast was −0.000181 [−0.000607, +0.000253]. Of the 0.020482 improvement over the base model, 0.020473 came from predicting the family mean more accurately. Only 0.000009 came from distinguishing sibling futures. The model's native input sampling omitted the informative observation in 14 of 32 families. All families remain in the analysis. These errors use LeWM's own representation and horizon and should only be compared within this study.

## What the first results distinguish

1. **Is the evidence observed?** At the native five-frame cadence in the LeWM study, 14 of 32 families have identical historical inputs across siblings, compared with zero at full frame rate. No selector receiving those identical inputs can distinguish the siblings. Keep all families in the primary analysis. Treat faster writes as a separate channel with a separate compute cost.
2. **Does keeping the evidence improve forecasts?** On Motion, the shared-reader visual gain against FIFO is 0.000239 [0.000165, 0.000317], while decoded position error increases by 0.000372 [0.000033, 0.000751]. The latter is an evaluation-only diagnostic. Aggregate visual accuracy can obscure a failure to resolve the relevant ambiguity.
3. **Can a drop receive credit for a distant forecast?** In the historical PushT diagnostic, holding the trajectory, predictor and current candidate pool fixed while changing later survival changes the sign of the current retention advantage in both renderings. Full protection depends on privileged information. A deployable remedy requires a separate training comparison.
4. **Does the physical advantage require adaptive retention?** In unmarked three-probe PushT a 64-byte streaming summary scores 83.16% compared with 83.68% from full history. This leaves too little room for the prespecified 10-point advantage even under the 86.67% factual ceiling. In the late-target pilot, a 64-byte summary scores 65.56%, compared with 67.33% from full history and 33.19% from recent input. The tested causal reference recovers 41.8% of the full-history gain, below 70%. It is a feasible rule from a finite menu. A better policy remains possible. The pilot uses paired replays of independently simulated stations with a stricter rotation tolerance and does not test interactions between the objects.

With visual feedback during execution, full history improves two-station success by 6.94 percentage points [5.97, 7.95] over recent-only. This is a different execution rule from the open-loop comparison. The separate [movable-payload check](../physical_qualification_slider_20261212/README.md) passed isolated tests but failed under contact. The nominal lock drifted and the weak side pushes exceeded the rail tolerance. Job 26371033 ended this feasibility test under the [original stop rule](../physical_qualification_slider_20261212/plan.json). No physical benchmark or confirmation inference was based on that mechanism.

## Delivery schedule

Dates are targets. A failed gate is a result. None of these dates permits using confirmation families to choose a method.

| Date in December | Deliverable | Dependency |
|---|---|---|
| 12–13 | Complete first acquisition and adaptation comparisons, branch-cost intervention, first initialization and temperature grid, physical screening and release checks. Draft definitions and analysis code concurrently. | Development families only. |
| 13–14 | Complete crossed seeds and equal-compute comparison. Compare fixed-state objectives and continuations. Validate matched delays. Exercise the independent predictor on its native interface. | Check warm starts, archived feature compatibility, simulator replays and exact DP gradients. |
| 14–15 | Run the delay comparison, transfer promising interventions to neutral inputs, finalize physical eligibility and run forecast versus regret supervision if eligible. | Require all physical gates and matched alternatives. |
| 15–16 | Freeze a primary contrast, task, data split, seeds, thresholds, checkpoint, costs, uncertainty and decision rules for every eligible confirmation. Record configuration hashes before scoring. | Resolve all design choices on development data. |
| 16–17 | Run frozen confirmation only for qualified claims. Prepare paired estimates, seed grid, resource counts and negative controls. | Keep the test set closed if the relevant protocol is incomplete. |
| 18 | Reconcile receipts, rerun integrity checks, verify paired intervals and regenerate figures and tables independently. Complete manuscript text and appendix. | Flag incomplete or ambiguous evidence explicitly. |
| 19 | Deliver a claim-by-claim evidence assessment and the reproducibility package by noon. | Restrict conclusions to the strongest supported level. |

## How work is accelerated

- Queue independent jobs together. Start each dependent analysis once the matching reader and selector are available. Use the same accelerator and software inside the initialization comparison. Keep CPU jobs for replay, warm starts, receipt validation, bootstrap estimates and branch diagnostics.
- Reuse immutable inputs and forecasts only when the reader and observations match. Cache shared computations across arms. Keep the costs of cache creation visible. When the reader or display changes, regenerate affected costs.
- Prepare matched analyses, tests, figures and manuscript tables during training. Maintain individual seed and family records alongside summaries. Count sibling trajectories and multiple goals as correlated observations within family.
- Maintain a single primary comparison per locked claim. Report other comparisons as secondary and show unsuccessful runs. A paired interval spanning zero is inconclusive. A gain over FIFO alone does not demonstrate benefit over a recent-only model.
- Preserve D, G and H as the protocol's follow-up program, including query-density controls, scalable estimators and online adaptation. The December milestone covers the first-paper evidence. Follow-up studies do not determine which primary comparisons are reported.

## Evidence required for claims

**Learning a useful history.** Compare the learned policy with recent-only, equally trained empty input and the strongest eligible matched alternative. Require a content intervention. Report forecast quality and task outcomes separately. Measure shared-reader and adapted effects independently.

**Long-horizon credit.** Measure reach, action probability, downstream cost differences and temperature on the same nodes. Intervene on future survival under fixed inputs. Require controlled training comparisons before claiming an optimization remedy. Historical reader evidence is insufficient for a claim about the annotation-free method.

**Physical decisions.** Require at least 15 percentage points full-history improvement over recent-only, at least 70% recovery by a causal bounded policy, and at least 10 points above the strongest simple alternative. Include reactive, recurrent and identification controls. A privileged ceiling does not constitute a causal reference. If these tests fail, preserve the negative control and withhold the physical superiority claim.

**Independent transfer.** Check the native predictor against persistence and shuffled actions before interpreting adapted retention. Lower representation error alone cannot justify a physical-control claim.
