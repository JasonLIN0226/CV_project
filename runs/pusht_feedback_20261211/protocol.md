# PushT feedback timing

The primary comparison changes when a proposed deletion earns feedback. Every forecast comes from the same released two-slot I-JEPA reader for its corpus and seed. The reader receives the retained pair, four recent frames and the next twelve actions. Define the observed-future loss at clock $t$ as the mean standardized-feature MSE at +6 and +12. There are no cue labels in the selector inputs or loss. The original reader training included cue-selected memories and used the original query clock.

| Arm | Episode objective |
|---|---|
| Final only | $L_q$ |
| Per step | $0.5 L_q + 0.5 \sum_{t=6}^{q-1} L_t/(q-6)$ |

The main comparison preserves the released training recipe. At each sampled decision, price all three deletions while holding the two survivors fixed for later forecasts. Normalize and exponentiate the three negative costs, then fit the original 256-wide scorer with cross-entropy. Both arms use the five original behavior policies, two rounds of greedy data aggregation, 30 epochs per round and greedy evaluation. The separately replayed released checkpoint measures retraining variation.

A second matched comparison uses one policy-improvement step from the same released stochastic selector. Sample training prefixes from that selector. For every feasible successor pair, recursively integrate the later forecast errors over its learned distribution of future deletions. Fit two new scorers to the resulting three-way targets on identical prefix samples, with the same optimizer and epochs. Deploy greedily. This is a single update from a common policy.

The reader and selector seeds are 17, 29 and 43. Each corpus has 960 training families and 32 validation families with three center-of-gravity variants each. v5c includes a visual distractor. v5b is the clean control. Use the existing validation split. The primary endpoint is final-query MSE averaged over the two horizons. Also report earlier-clock MSE, marker retention, sibling identification, cue swapping and the no-history control. Estimate paired differences by averaging over siblings and the three seeds within family, then bootstrapping families within each corpus. The two corpora share a design and are reported individually.

## Follow-up after the first two clean seeds

The per-step fit dropped the final cue more often on both initial clean seeds. To diagnose whether the reader rewarded this at earlier clocks, compare correct-cue and recent-only forecasts separately where sibling futures are identical and where they diverge. Measure the recent observations and actions as well as the targets.

Fit one binary history-use gate per nonterminal clock and horizon on the training families alone. Enable the two-frame reader if its MSE on histories retained by the released selector is lower than the recent-only reader's MSE. A disabled gate returns the same recent-only forecast for every candidate memory. Keep the original reader mandatory at the terminal query. Repeat the per-step fit with this calibrated reader using the canonical CPU settings. Report both original-reader earlier MSE and deployed calibrated earlier MSE. This follow-up was motivated by validation results, so its validation performance is exploratory.
