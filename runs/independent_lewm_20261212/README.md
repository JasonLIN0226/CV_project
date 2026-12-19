# Does the public LeWM forecast local dynamics on our PushT data?

**TL;DR** The untouched [LeWM PushT release](https://huggingface.co/quentinll/lewm-pusht) passes both development checks on v5b. With distractors on v5c it still responds to actions during contact, while its ordinary-step advantage over persistence is inconclusive. At its native stride, 14 of 32 families lose every distinguishing early observation before a memory selector sees them.

[Prospective selection](protocol.md) · [Frozen preflight](development.md) · [Architecture and normalization](interface.md) · [Paired results](development.json) · [Cadence diagnostic](diagnostics.json)

The [subsequent clean acquisition comparison](acquisition.md) found a large error reduction with the empty adapter alone. The learned selector minus empty adapter was −0.000181 [−0.000607, +0.000253] on the 32 development families. This comparison leaves the contribution of memory unresolved.

## Local predictions

Model weights, visual processing, native three-frame context, five-action chunks and one-block horizon are fixed. The [interface checks](interface.json) passed. The data consist of 32 existing validation families with three siblings each, rendered without (v5b) and with (v5c) distracting dots. Each episode contributes one ordinary block ending just before the test push, then two contact blocks. Each forecast uses observed history through that block's starting frame. The second contact forecast includes observations from the first contact, so interpreting these as a two-step open-loop rollout would be incorrect.

MSE is measured in the model's 192-dimensional projected representation. Persistence copies the latest encoded observation. Shuffling replaces the outgoing five-action chunk with the same-clock chunk from each other family, keeping the two earlier chunks and all input frames fixed. We average errors over all 31 possible donors per family.

| Rendering and stage | Native | Persistence | Shuffled actions | Native − persistence, 95% interval | Native − shuffled, 95% interval |
|---|---:|---:|---:|---:|---:|
| v5b ordinary | 0.00554 | 0.01181 | 0.02442 | −0.00627 [−0.00924, −0.00351] | −0.01888 [−0.02433, −0.01386] |
| v5b contact | 0.07651 | 0.34903 | 0.37620 | −0.27252 [−0.29027, −0.25462] | −0.29969 [−0.33090, −0.25397] |
| v5c ordinary | 0.25083 | 0.25721 | 0.25676 | −0.00638 [−0.01735, +0.00466] | −0.00593 [−0.01529, +0.00369] |
| v5c contact | 0.07675 | 0.34903 | 0.37551 | −0.27228 [−0.28997, −0.25433] | −0.29876 [−0.32974, −0.25360] |

The two development criteria require the upper bounds for ordinary native minus persistence and contact native minus shuffled to be below zero. We resample 32 families jointly across methods, windows, siblings and renderings 20,000 times. Donor averages are recomputed from the resampled families, excluding every copy of the receiving family. The v5c ordinary block crosses from a distractor-bearing history to the clean last gap frame. The high projection error on that transition affects persistence as well. Additional controlled image interventions would be needed to identify the mechanism.

## Can the native input stream support retention?

At the start of the first contact block, all three siblings have exactly identical current contexts and commands. If the fixed prediction is $p_i$ and the three future embeddings have mean $\bar y_i$, the mean squared error splits as

$$
\frac{1}{3d}\sum_{j=1}^3 \|p_i-y_{ij}\|^2
=\frac{\|p_i-\bar y_i\|^2}{d}
+\frac{1}{3d}\sum_{j=1}^3\|y_{ij}-\bar y_i\|^2,\qquad d=192.
$$

The second term cannot be eliminated by a predictor limited to identical inputs. Its observed average is 0.00612 [0.00501, 0.00739]. This accounts for 15.9% [12.0%, 20.8%] of first-contact error on v5b and 15.7% [11.9%, 20.4%] on v5c. The total errors on that block are 0.03839 and 0.03897 respectively. These fractions quantify one source of potential benefit. They neither establish learnability nor bound all possible gains from history.

A post hoc RGB audit found all three pre-context histories distinct at full frame rate in all 32 families. Keeping every fifth observation aligned to the query leaves all three distinct in 18 families and makes all three identical in 14, under either rendering. A selector operating only at that cadence cannot recover the distinguishing frames in those 14 families. A higher-rate memory channel would change the observation budget. Such a comparison should keep the native forecast input fixed, give all retention methods the same extra stream, charge the frame encodings and report the native-cadence control separately.

## Scope and cost

- The native reference passes on v5b only. This result supports local prediction and sensitivity to the correct planned action. It does not establish that adding memory improves this predictor or changes task success. No model fitting, action selection, new simulation, test split or confirmation evaluation occurred.
- [Scoring](../../scripts/evaluate/independent_lewm.py) used Torch CPU job 26370103 (73 s). Each variant required 576 frame encodings, 288 native forecasts and 9,216 donor forecasts including the diagonal consistency check. Per-episode results are archived for [v5b](v5b_outcomes.npz) and [v5c](v5c_outcomes.npz).
- [Mechanism checks](../../scripts/evaluate/independent_lewm_diagnostics.py) used CPU job 26370115 (68 s) with zero added model calls. The [interface report](interface.md) records the source archive, action conversion, software versions, compute, failed range guard and exact revision.
- The [v5b acquisition plan](acquisition_plan.md) and [machine-readable settings](native_config.json) retain native stride, all 32 families, and matched A0, A-empty, random, FIFO and learned retention. The [launch record](acquisition_jobs.md) identifies checks and dependencies. Confirmation requires a separate locked protocol and untouched families.
