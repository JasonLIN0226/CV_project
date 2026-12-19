# Can a world model trained with the full archive use just two retained observations?

**Development rehearsal only.** This prospective design draft uses the same previously explored 32 PushT v5c validation families. It adds a within-family intervention and explicit practical thresholds after seeing the [earlier development results](../acquisition_transfer_20261212/results.md). No new family collection, reserved evaluation access, model fitting or confirmation inference is part of this run. A separate signed-off lock is required before any independent replication.

[Design constants](design.json) · [Motivation and scope](../roadmap_20261212/acquisition_confirmation.md) · [Scoring](../../scripts/evaluate/acquisition_pusht_content.py) · [Launcher](../../torch/acquisition_pusht_content.sbatch)

## Fixed comparison

Use the existing v5c A0 recent-only predictor, A-empty control, and full-history A6 adapter trained on ordinary observations without cue labels. Freeze the three existing seed pairs (17, 113), (29, 127), (43, 149). The primary selector is the original A6 two-slot transfer fit at epoch 30, trained by exact DP on observed terminal futures. Each of two slots stores a projected frame, preceding action and age. All decisions use the causal stream, four recent observations, the two surviving slots and the incoming item. Score greedy decisions on CPU and audit them against the archived validation results before a lock. Preserve earlier outputs. No checkpoint or seed selection.

For each trajectory and each scored query, evaluate the following conditions.

- **A0** uses the recent observations and actions plus the planned commands only. **A-empty** adds the matched residual adapter trained with empty slots.
- **A6 two slots** uses the exact selected pair under the frozen full-history adapter. **Masked** uses that same adapter after masking both slots and all slot metadata.
- **Alternative sibling** replaces both stored image features with the other sibling’s features at the exact selected timestamps. Keep the query, ages, recent stream, planned controls and original target fixed. Verify all three siblings have identical actions, query clocks and recent inputs. Never rerun selection on the donor. Compute the loss separately for each of the two other siblings, then take their mean. Average errors, not predictions. Include cases where the replacement changes nothing. No cue positions or class assignments are needed. A swap effect measures content dependence given the selected times.
- **Comparators** include the hardware-matched trained full-forecast imitation selector, the original A4 selector on the A6 model, maximum visual distance, FIFO, uniform reservoir (exact pair expectation) and the unbounded full archive. None of these controls selects the primary arm. The two trained selectors address distinct training signals. A benefit against masking alone cannot show superior retention against other learned policies.

## Endpoints and decision rules

The primary forecast is at the final query. Average squared errors across all 5,120 standardized I-JEPA coordinates, horizons +6 and +12, the three siblings and the three fixed seed pairs, respectively. Retain all 32 family scores, with the episode-level horizons and paired per-seed means. The adverse-effect query uses the same calculation twenty frames earlier. Use 20,000 paired percentile resamples of physical families, seed 6121729. Preserve every seed, sibling, horizon and intervention jointly within a family. Intervals are conditional on these fitted models.

Let L be the primary policy's mean final loss. The joint **terminal content** criterion requires every upper endpoint of the two-sided 95% paired intervals below zero.

| Contrast | Requirement |
|---|---|
| L − 0.95 × A0 | More than 5% lower error than the recent-only world model |
| L − 0.95 × A-empty | More than 5% lower error than extra empty-memory training |
| L − masked | A gain when the two selected slots are available |
| L − alternative sibling | A gain from their episode-specific content given the selected times |

Use a conjunction of all four tests. Each component must pass. The 5% threshold is a proposed practical criterion for prediction error and has no established relationship to task success. A separate **earlier preservation** criterion requires the upper interval for L at the earlier query minus 1.05 × A0 there to be nonpositive. Report that result even if every terminal criterion passes. Other contrasts are descriptive. A missing family, failed integrity check or incompatible checkpoint invalidates a run. An interval crossing zero leaves the associated difference unresolved. The claim is specific to marked observations, frozen in-project world models and offline forecasts. A6 was trained with dense histories, so a positive result does not imply acquisition with only two historical slots during training.

## Candidate independent replication, disabled

A prospective sample could use the first 32 accepted v5c families from a new seed block beginning at 2026960000, disjoint from each of the generator's train, validation and evaluation ranges. Iterate in order up to 999 candidates. Apply exactly the original class-symmetric validity rules at radius four with two distractor dots. Save all rejection reasons. Stop if 32 valid families cannot be collected. No redraw or exclusion based on model predictions, sibling differences in outcomes, cue recoverability or test success. Include three siblings per family and retain the original randomized sibling assignment. Never call the old all-splits collection entry point, which would regenerate the original evaluation split.

Before approval, verify generator and encoder software, the paired intervention and development replay. Before collecting anything, lock the proposal, source hashes, fresh seed block, checkpoint and basis hashes, resources, preprocessing, arithmetic, deployment and decision rules. Use a separate directory for any later generation. Reuse the unchanged rank-128 training basis and pinned I-JEPA grid2 encoder. No refitting, tuning, optional stopping, alternate seeds or threshold changes after fresh access. Leave the existing evaluation set for a separate coordinated study.
