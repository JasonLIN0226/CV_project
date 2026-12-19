# Does the value of observed outcomes depend on the reader?

This exploratory AI2-THOR study follows the [earlier comparison](../room_learned_comparison_20261212/reader_effect.md). The earlier reader used extra reference images in development kitchens and changed both training costs and deployment forecasts. Here each reader receives a single ordinary RGB view. We vary training and deployment readers independently. No reference images, comparisons to another arrangement, online adaptation or room-specific calibration enter the models.

Use the [archived GLX capture](../room_feedback_20261211/protocol.md) for cabinets and drawers and for switches and appliances. Train in kitchens 1–16. Evaluate in the five previously inspected development kitchens 21–25. Use seeds 17, 29 and 43, paired across arms. No new simulator interactions or confirmation rooms.

## Matching the original reader

The [first run](../room_reader_quality_20261212/README.md) used numeric room order for the early and augmented readers. The archived reader concatenated rooms in filename order. This changes which examples share a minibatch. Here the early and augmented readers use the original training order and four CPU threads. Each run also fits the unaugmented 45-epoch reference from the same initialization and checks every weight for exact equality to the archive. Rescore with two threads as before. Keep the distinct out-of-fold calibration procedure in numeric order so its four folds and scores stay fixed. The earlier run remains available to measure sensitivity to order.

## Four frozen readers

Use the same SiteReader and training targets derived from physical restoration outcomes. Fix these variants before training any new selectors. Do not rank or select checkpoints using development performance.

| ID | Definition |
|---|---|
| rgb | Original frozen 45-epoch RGB checkpoint, also the fixed source of selector features |
| early | Same training recipe and initialization, stopped at epoch 5 |
| flip | Same 45-epoch recipe with independent 50% horizontal flips on training views only |
| platt | Original RGB logit z, mapped to sigmoid(a z + b) using a single positive slope and intercept per task and seed |

For Platt calibration split the 16 training rooms by the remainder of (room − 1) divided by four. For each fold fit the original 45-epoch reader from the same initialization on the other 12 rooms. Use all 768 out-of-fold training-view logits with their measured labels. Minimize mean binary cross-entropy plus 0.001 times ((a − 1)² + b²). Apply the fitted coefficients to the frozen original reader in every room. Only the coefficients use cross-fitting. Training histories for the selectors use the ordinary final readers. The four extra reader fits are a preparation cost shared across targets.

Measure single-view Brier and accuracy against the designated site's measured state over 8 arrangements × 6 camera slots per development room, with repeated poses weighted as captured. Also measure each full-prefix forecast's Brier and restoration success over all requests. Lower Brier is better. Epoch count, augmentation and confidence calibration do not guarantee a particular quality ordering.

## Matched comparison

Within each training reader compare observed command outcomes to imitation of that reader's full-prefix command forecasts. Use [the identical exact DP](../../scripts/train_scorer/room_exact_dp.py) under the current stochastic policy for both. Differentiate terminal loss through all nine decisions. Average the three equally likely final requests for each of 768 training histories after checking their features agree. Both targets use the same cached view predictions. Imitation computes a full-prefix average without another encoder pass. This isolates prediction imitation, one component of Learning-to-Memorize.

Use two separate initializations. Fresh starts use identical random weights. Warm starts use the same original terminal supervised RGB checkpoint and therefore inherit observed outcomes even in imitation. Fix the width-48 selector, four recent views and two memory slots, original RGB features and confidences, hidden final request, example order, AdamW at 0.001 with 0.0001 weight decay, gradient clipping at 1, 30 epochs of 12 batches of 64 histories, 360 updates and 3,801,600 candidate pools per selector. Retain the final epoch. Reuse archived original-reader fits after checking checkpoint digests, replayed greedy paths and scores. Save every new fit and its path. Auxiliary reader preparation varies between conditions. The selector training budget is matched within each contrast.

## Estimands

Replay each greedy path against all four deployment readers. A readout change never changes the path. For each deployment reader choose the higher-probability command (positive at a tie) and look up the visited, verified transition for task, room, reset, site and command. Preserve all 720 requests per task and seed. These are repeated queries over 120 measured transitions across both tasks.

For each task and start define G(i,j) as observed-target success minus imitation success with training reader i and deployment reader j. Primary endpoint is G(i,i) in percentage points. Secondary endpoints are terminal Brier and requested-site retention. Compare each variant i to the original reader r.

| Contrast | Interpretation |
|---|---|
| G(i,i) − G(r,r) | Overall shift in the relative benefit of outcome training |
| G(i,r) − G(r,r) | Change training prices alone, hold readout fixed |
| G(r,i) − G(r,r) | Change readout alone, hold paths fixed |
| G(i,i) − G(i,r) − G(r,i) + G(r,r) | Residual interaction of pricing and readout |

Report all crosses. Pair within room before averaging seeds, preserving every route, arrangement and request. Compute descriptive 95% percentile intervals over all 3,125 ordered five-room bootstrap draws. These condition on the fitted seeds and have no multiple-testing adjustment. Do not infer a causal effect per unit of reader quality from four heterogeneous interventions.

## Reproduction

Run [the Torch launcher](../../torch/room_reader_quality.sbatch) with argument `fit` as an array 0–5, cabinets then switches in seed order. Run the same launcher once with `report` after all six fits finish. See [training](../../scripts/train_scorer/room_reader_quality.py) and [aggregation](../../scripts/aggregate_results/room_reader_quality.py).

Torch array 26422708 reproduced all six 45-epoch reader checkpoints exactly before fitting the controls. Report job 26422709 also verified that the original and calibrated readouts and their paired policy outcomes were unchanged from the first run.
