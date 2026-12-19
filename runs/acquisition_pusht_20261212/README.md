# Learning to read historical evidence in PushT

**TL;DR** A full-history adapter trained without cue annotations substantially lowered terminal prediction error on both development variants. A two-slot policy with exact future credit showed no clear advantage over simpler retention rules. Masking both slots produced no detectable change in the shared reader’s error. The benefit under full access did not transfer to the earlier prediction task.

## What changed

The model predicts the +6 and +12 observations from the four latest I-JEPA embeddings, corresponding actions and twelve planned actions. A0 trains solely on these inputs. Its weights then stay frozen for the initial comparisons. A-empty trains an additional residual network with both historical slots always masked. A2, A3 and A4 use one common residual network trained on a mixture of history conditions. A4 learns an eviction policy using exact dynamic programming over all possible retained pairs, then deploys greedily. A6 gives an equally sized, separately trained adapter every earlier frame. Both the rank-128 input projection and the rank-128 future basis use ordinary training observations. Neither stage amplifies differences between related episodes. Each score includes the residual error outside the output basis.

### Primary paired contrasts

Mean standardized MSE across both horizons and all 5,120 coordinates. Each cell reports the first method minus the second, with its paired 95% interval. Negative values favor the first method.

| Contrast | Clean | With distractors |
|---|---:|---:|
| Learned A4 − recent A0 | −0.001363 [−0.004016, +0.001209] | +0.000075 [−0.002931, +0.002849] |
| A4 − A-empty | −0.001410 [−0.002775, −0.000030] | −0.001830 [−0.003331, −0.000355] |
| A4 − same reader, masked | +0.000125 [−0.000153, +0.000406] | +0.000055 [−0.000211, +0.000321] |
| A4 − same reader, swapped | −0.000113 [−0.000595, +0.000372] | −0.000092 [−0.000515, +0.000351] |
| A4 − uniform reservoir | −0.000028 [−0.000187, +0.000132] | +0.000091 [−0.000015, +0.000208] |
| A4 − FIFO | −0.000097 [−0.000298, +0.000108] | +0.000035 [−0.000117, +0.000193] |
| A4 − best observed simple rule | +0.000029 [−0.000112, +0.000185] | +0.000165 [−0.000003, +0.000336] |
| Full A6 − A0 | −0.184550 [−0.229496, −0.135281] | −0.100494 [−0.142042, −0.060250] |
| A6 − same reader, swapped | −0.416217 [−0.505672, −0.328929] | −0.302868 [−0.386029, −0.224531] |
| Earlier query, A4 − A0 | +0.023387 [+0.020101, +0.026799] | +0.011296 [+0.007375, +0.015127] |
| Earlier query, A6 − A0 | +0.256159 [+0.226431, +0.284571] | +0.170289 [+0.145182, +0.197790] |

The best observed simple rule was max-distance in the clean condition and first-two in the distractor condition. These two intervals are for the named individual rules and do not account for selecting the best after scoring. All five separate simple-rule comparisons include zero. The stochastic and greedy A4 errors are also indistinguishable at this precision.

**How to interpret the small win over A-empty.** A4 narrowly improves on the separately trained capacity control. Within A4 itself, the reader shows little response to either removing all historical content or replacing it with age-matched content from another family. Different adapter training distributions could explain the A-empty comparison. The evidence does not establish a benefit from the learned policy's retained content.

**When dense history helps.** The large A6 benefit disappears when its inputs are masked or swapped. The earlier probe occurs twenty frames before the main query. Its future targets are identical across siblings, and terminal-only training degrades performance there. This is a distribution shift in query time. It does not establish that every form of earlier history is irrelevant.

## What constrains two-slot performance?

Even a selector with access to the future could lower A4's terminal error by at most 0.39% on clean images or 0.49% with distractors, holding its reader fixed. With A6 restricted to two slots, pairs containing one cue have lower mean error than pairs containing zero or two. Changing only that cue to the corresponding frame from another sibling increases error in both renderings. The original selector keeps a cue in 66.0% of clean examples and 0.7% of distractor examples. Cue labels are confined to this post-fit analysis.

[Frozen-reader comparison](round_results.md) · [Cue-count analysis](cue_count.md) · [Two-slot selector refit](../acquisition_transfer_20261212/README.md) · [Matched imitation objective](../acquisition_imitation_20261212/protocol.md)

## Evidence and limits

These mechanism studies reuse the clean and distractor versions of 32 development families, each with three siblings. Training uses 960 separate families. The intervals use 20,000 paired family resamples, holding the three fixed reader–selector seed pairs together. They condition on the fitted models and, where applicable, the particular donor assignment. Cross-family swaps are a stress test because donor reuse can couple observations. Contrasts are exploratory and unadjusted for multiplicity. The marked scenes, recorded physical actions and in-project recent predictor limit generalization. No simulator interaction, fresh confirmation or closed-loop task success is measured here.

A4 uses 1,056 persistent history bytes and A6 uses up to 27,984. The two-slot selector added about 18.6 ms per complete stream of 96 batched examples, excluding encoding and final decoding. A4 computes its terminal costs once and then reuses them for all 1,350 selector updates. The scorer uses no fresh world-model calls during these updates. Hardware varies across runs.

[Acquisition protocol](protocol.md) · [All acquisition estimates and costs](results.md) · [Acquisition scores and paired intervals](summary.json) · [Reader-update protocol](coadaptation.md) · [Cross-attention and joint protocol](additional_arms.md) · [Visual error decomposition](signal_protocol.md) · [Schedules](settings.json) · [Reproduction](reproduce.md) · [Jobs](jobs.md)
