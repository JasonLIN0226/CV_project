# What does a world model gain from two retained observations?

**TL;DR** On marked PushT, a world model trained with full histories can use two old observations to improve late forecasts. Its earlier forecasts suffer. Optimizing the selector's own future decisions can preserve final accuracy when intermediate losses are added. Evidence for a general improvement over trained competitors remains weak. The physical controls leave too little demonstrated room for a ten-point selection gain.

[Research design](../../docs/context-retention-for-pretrained-world-models.md) · [Milestone schedule](../context_retention_20261212/README.md) · [Methods and evidence](manuscript.md) · [Reproduction](reproduction.md)

[Question-by-question status, December 13](roadmap-status.md) covers the three paper claims, completed comparisons and open questions.

[Work moved to the Mac](local_reports/README.md) · [Interim matched training comparison](local_reports/h200/reports/first_both/README.md) · [Decision diagnostics](local_reports/h200/reports/nodes_first/README.md)

## December 13 findings

- [Matched trained alternatives](../acquisition_mixed_start_20261213/README.md) support a conditional advantage. The reference beat 15 of 17 trained configurations on clean mixed forecasts and three with distractors. No exact policy clearly beat 16-path policy gradients from the same start on mixed error. [Observed-future versus imitation training](../acquisition_learned_20261213/verified.md) reversed on clean trajectories after supervised initialization.
- [Scoring every eligible query](../acquisition_clock_controls_20261213/README.md) showed why the forecast objective matters. The reference reduced final error on both renderings and increased earlier error. With 50% weight on the last query it improved over recent only by 5.7% on clean PushT and an inconclusive 0.7% with distractors. Equal weight per query favored recent only on both.
- [All 18 transferred report jobs](local_reports/README.md) finished on the Mac. On the original world model, rebuilding one unmatched pair preserved the small final-only loss from switching to RL instead of continuing supervision on distractors.
- [When memory is compressed](../physical_packing_20261213/README.md) affected success even at identical final storage. The eight-station response summary gained 24.13 points by using more working precision. The [historical access test](../physical_age_20261213/README.md) showed value in earlier interactions even when the last 80 historical updates were withheld. These are engineered control results.

## Decisions supported by development data

| Question | Evidence | Interpretation |
|---|---|---|
| **A** · Can the world model use old content? | [Acquisition and independent model](acquisition.md) · [Matched siblings](../acquisition_content_dev_20261212/development.md) | On PushT with distractors, changing just the retained content raised late MSE by 0.281. At an earlier forecast the effect was close to zero. |
| **B** · Does switching to RL help? | [Matched crossover](../optimization_crossover_20261212/README.md) · [Learned baselines](../optimization_h200_20261212/learned/full/README.md) · [H200 study](../optimization_h200_20261212/README.md) | From a final-only start, DP preserved late accuracy better than continued supervision under mixed feedback. Final-only DP showed no consistent advantage. |
| **B3–B5** · Where is credit lost? | [Survival intervention](../optimization_pusht_20261212/survival_development.md) · [Fixed-state objective comparison](../optimization_pusht_20261212/objectives_all.md) · [Visual model controls](../room_reader_quality_matched_20261212/README.md) | A valuable observation can be worthless to retain now if it will be dropped again. The continuation intervention diagnoses this effect using privileged information. |
| **C** · Should we update the world model too? | [Isolated comparisons](acquisition.md) · [A6 adapter controls](../acquisition_adapter_cross_20261213/README.md) | The original sparse adapter favored fixed training contexts. A6 adaptation on selected histories helped late forecasts, but a trained empty adapter did better earlier. Keep the world model frozen for selector comparisons. |
| **D** · Does denser feedback help? | [Design](feedback.md) · [All 42 fits](../room_feedback_density_20261212/summary.md) | At fixed query weighting, integrating every clock removed query sampling noise without a clear gain in restoration success. |
| **E and F** · Does the physical task need adaptive selection? | [Qualification and size sweep](physical.md) | Hidden physics changed the best action. All three primary designs failed a required performance gap. Keep them as controls. F2 and F3 require a qualifying design. |
| **G1** · Does a latent state help? | [System comparison](representations.md) · [Paired results](representation_results.md) | A recurrent state improved cabinet restoration by 3.24 points over trained frame eviction at the same 256 bytes. Switch results were inconclusive. |
| **G2** · Can cheaper estimates replace exact credit? | [Design](scalability.md) · [Costs and results](../room_credit_estimators_20261212/summary.md) | Four sampled continuations ranked actions better than a learned critic. For this small graph the samples used more policy evaluations than exact DP. |
| **H** · Should a deployed robot keep updating? | [Online study](online.md) | The primary joint update comparison was inconclusive. Online selector updates helped against offline updates during the shift but lost to frozen deployment overall. |
| **§12** · How strong is a pretrained visual prior? | [Offline M4 Pro pilot](vlm/README.md) | The 500M model usually dropped the oldest view. A frontier-model test remains open. |

## Reading the figures

![Crossover of initial training and feedback on PushT](figures/training.png)

The horizontal scale measures the advantage over continuing cross-entropy. The blue point can move substantially while the orange point barely moves. The unchanged starting model is a third reference in the [full results](../optimization_crossover_20261212/cross_both_omit.md).

![Paired final and earlier error changes on PushT](figures/content.png)

The control at twenty frames earlier is a single forecast. The previous figure's mixed objective averages over **all** earlier forecasts before combining with the final one. The two figures also use differently trained world models.

![After a shift and over all visits](figures/deployment.png)

## Scope

These comparisons use development data unless an explicitly locked study says otherwise. Intervals resample physical families or kitchens while keeping all sibling outcomes, seed pairs and conditions together. They condition on the fitted models. The two PushT renderings reuse physical families. The household comparisons reuse five kitchens per task. They cannot be counted as independent replications.

[Confirmation assessment](acquisition_confirmation.md) · [Evidence requirements](../context_retention_20261212/README.md#evidence-required-for-claims) · [Figure generation](../../scripts/aggregate_results/roadmap_figures.py)
