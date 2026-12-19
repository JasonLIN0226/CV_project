# Two-byte streaming controls on combined FetchSlide tasks

Development only. The original [station](stations.md), [two-output](tandem.md) and [offset follow-up](offset_followup.md) scores preceded this check. The models and comparisons below were fixed before running the new controls. Use the existing [three-material bank](patches.md) only, with no additional physics trials or changes to action menus.

| Task | Trials | Independent development groups | Goal after the last write |
|---|---:|---:|---|
| 2, 4 or 8 stations | 8 | 24, 12 or 6 | Pick a station and deliver one puck |
| Double delivery | 8 | 24 | Both pucks must reach the requested distance |
| Offset | 8, 12 or 16 | 24 | The difference of final travel distances must match the requested offset |

Build exactly the archived paired groups and trial order. Each group contributes 24 paired profiles, each with five possible goals. For every controller one write takes only the current state and a byte encoding one elementary launch ID plus a 5 cm travel bin. The late goal indexes the completed action predictions. Each controller receives one final prediction table covering 16 actions and five goals. A compound action corresponds to a pair of launches. The ID used to calibrate the device refers to a **single** launch, even when the output action is compound.

Use the [response support and six-prototype filters](filter.md) and [projected belief filter](filter_belief.md) unchanged. Training inputs are 16 measured response bins and the 16 × 5 success table per joint training profile. Belief codebooks use prefixes up to eight trials even on longer sequences. Filters use one unsigned 16-bit index across writes. Count dictionary and model storage separately. No independent-cell factorization. Compare a [two-byte quantized GRU](../../scripts/evaluate/physical_fetch_gru.py) using only the ordered training trial stream and training success table, 60 epochs, final checkpoint. Reuse verified station GRU decisions. The other GRUs receive the same number of calibration records at training and evaluation. Use seeds 17, 29 and 43 for all stochastic fits. Average scores across fits, with no ensemble at deployment. Support is deterministic.

Recompute archived scores from decisions before comparison. Report the strongest archived fixed rule, the approximate causal pair reference and all four compact methods, with the same controller scores reused for both offset world models. Compare the causal reference and the privileged two-trial bound against the strongest available simple alternative in this panel, counting all four compact methods. Report factual headroom separately. Use 20,000 whole-group paired bootstrap samples with seed 191223, keeping all profiles, goals and fits together. Intervals are conditional on the fitted models and observed choice of best control. This exploratory screen cannot establish E3 qualification. Other controllers and development replication remain necessary for promising cases.
