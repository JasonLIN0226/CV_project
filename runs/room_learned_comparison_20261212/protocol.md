# Head-to-head comparison of learned retention policies

This exploratory analysis reuses the [AI2-THOR development data](../room_feedback_20261211/protocol.md). Train on kitchens 1–16 and evaluate in kitchens 21–25. The original DP and supervised results were already known when we designed this follow-up. No confirmation data or new robot interactions enter this study.

## Which comparison answers which question?

| Training method | Target | How later deletions enter training |
|---|---|---|
| [Our exact DP](../../scripts/train_scorer/room_exact_dp.py) | Measured restoration outcomes | Sum over every reachable memory with its current policy probability |
| [Full-history imitation](../../scripts/train_scorer/room_dp_imitation.py) | Frozen reader's forecast with every observation available up to the query | Same exact DP |
| [REINFORCE](../../scripts/train_scorer/room_dp_reinforce.py) | Measured restoration outcomes | Sample the current policy and apply the return from the current decision onward |
| [Earlier supervised selector](../../scripts/train_scorer/room_feedback.py) | Soft deletion labels from measured outcomes | Price the surviving pair as fixed, then aggregate training states across three rounds |

The first contrast isolates the output target inspired by Learning-to-Memorize. It omits feature distillation and uses the same selector as our method. The second isolates the policy gradient estimator. Both learned controls deploy the same greedy network as ours. The earlier selector is a secondary learned reference with a different optimizer schedule and training distribution. It is included in the ranking and excluded from claims about a single causal change. Fixed rules play no part in deciding a win here.

## Matched conditions

Use the original frozen RGB reader for the primary analysis. Give every selector the same causal features, four recent views and two historical slots. Hide the final request from the selector. Replay actions against the same 120 measured simulator transitions and score success against the original fixture state. Repeat separately with a calibrated reader using an extra all-zero image per pose, including in the evaluation kitchens. That privileged diagnostic supplies identical readout information to all methods within its table. The selector always sees the original features.

For each task and seed (17, 29, 43), start the three matched policies from the same randomly initialized width-48 network. Use the same training histories, AdamW at 0.001, weight decay 0.0001, gradient clipping at 1, 30 epochs, batch order and 360 updates. Use the last checkpoint. The three final requests share a prefix and their costs are averaged before training. Each batch has 64 distinct histories. Compare terminal feedback within a row and mixed feedback within a separate row. Mixed assigns half the weight to the terminal query and one sixteenth to each of eight earlier queries.

All three use the same cached candidate forecasts. Imitation additionally computes a full-prefix target from cached view probabilities for each training query. The full-prefix forecast must match a streaming per-site average. No extra visual encoder pass is needed. At deployment every selector chooses one of three drops per overflow without a teacher, extra view or simulator query.

**Secondary matched warm start.** To compare the previously highlighted warm-started DP with equally initialized competitors, repeat all three training methods from the very same earlier supervised RGB checkpoint for that seed and feedback schedule. The costs of pretraining therefore accrue to every method in this comparison. The calibrated runs retain the original RGB starting weights, as in the earlier DP study. This panel measures the effect of further training a supervised policy. Even the imitation arm inherits observed-outcome supervision. Keep it separate from the primary random initialization and compare within each feedback schedule.

DP scores 165 reachable candidate pools per history over nine overflows. REINFORCE cycles through 18, 18 and 19 independent paths per history across consecutive batches. The baseline for each path and clock is the average remaining cost of the other paths for that history. The three matched methods each score 3,801,600 pools per fit. This matches network evaluations and updates. Wall time and all auxiliary operations can differ. Check the expected sampled gradient against exact DP on a three-decision tree and replay archived DP choices before accepting a comparison.

## Reporting

The principal endpoint is restoration success under the ordinary RGB reader with mixed feedback. Report each task separately. Show terminal feedback, final Brier score, site coverage and privileged calibration as secondary results. Compare our policy directly with every trained comparator without selecting a different seed or schedule after seeing results. Pair within room, preserving all three seeds, routes, arrangements and requests. Show all 3,125 ordered five-room bootstrap samples as two-sided percentile intervals and retain the raw differences by room and seed. With only five independent rooms, even five same-sign differences cannot reach 0.05 on a two-sided exact sign test. Treat the unadjusted intervals as descriptive. A higher point estimate alone is insufficient for a superiority claim.

## Reproduction

Use the [original DP checkpoints](../room_exact_dp_20261212/protocol.md), [calibrated DP checkpoints](../room_exact_dp_calibrated_20261212/protocol.md) and the archived GLX capture. The [imitation](../../torch/room_dp_imitation.sbatch) and [REINFORCE](../../torch/room_dp_reinforce.sbatch) Torch CPU arrays use indices 0–5. The [shared-start array](../../torch/room_learned_warm.sbatch) uses 0–5 for imitation and 6–11 for REINFORCE. Within each block, the first three indices are cabinets and drawers and the last three are switches and appliances, ordered by seed 17, 29, 43. Run the [report](../../torch/room_learned_comparison.sbatch) after both initial arrays finish. Use the same report with `--start warm` after the separate shared-start array.

The [aggregator](../../scripts/aggregate_results/room_learned_comparison.py) checks reader digests, aligned trials, forecast errors, physical success, gradient consistency and candidate counts. Each panel includes the earlier supervised policy at its own matching reader and schedule. In the JSON, `dp_minus` and `supervised_minus` use the indicated policy as the first term. Each seed's 720 evaluation rows remain grouped by room.
