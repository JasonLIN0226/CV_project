# Additional acquisition arms | development protocol

These extensions test whether changing the reader architecture or allowing joint fine-tuning alters the shared-reader result. They use the same observation-only train and development artifacts, final query, control clock, fixed reader–selector seed pairs, planned actions, two-slot budget and family bootstrap as [the initial acquisition study](protocol.md). The schedule was specified after the first A training log and before fitting any extension. These are exploratory comparisons. All learned selectors deploy greedily. Report expected stochastic loss alongside it. No evaluation families or cue annotations enter fitting.

## A5 | Cross-attention

Keep the matched A0 recent predictor frozen. Feed the hidden representation computed by its first context layer as a query into four-head cross-attention over the retained slot features and associated actions and ages. Initialize the correction output to zero. Pair a completely masked adapter with one trained on the diverse histories from A. Use the identical optimizer, schedule, batch order and dropout draws as for the corresponding residual readers. Freeze the reader and compute exact terminal pair costs, then train a fresh 256-wide selector using the same random start and 30 terminal-risk epochs as in A4. Compare learned retention with the masked, swapped, random, FIFO and diverse-rule controls under the same cross-attention weights. Apply the frozen A4 selector to A5 as a common-input readout comparison.

## A7 | Joint optimization

Start from each A4 checkpoint. Compare the following 30-epoch continuations, with three ten-epoch blocks and optimizer resets at block boundaries. Each block uses the same 64-episode order and selector schedule as the corresponding C0 continuation.

| Arm | Trainable components | Query loss |
|---|---|---|
| C0 reference | Selector only | Exact terminal prediction risk |
| Joint adapter | Shared residual reader and selector | Exact terminal prediction risk |
| A7 | Recent predictor, residual reader and selector | Exact terminal prediction risk |
| Joint empty | Recent predictor and its paired A-empty adapter | Terminal prediction with all memory slots masked |

The frozen I-JEPA encoder and the training-only normalization, input and output bases are fixed in every arm. “Trainable predictor” here means the downstream recent-context dynamics network. Use AdamW with learning rates 0.0001 for reader and recent network and 0.001 for selector, weight decay 0.0001 and separate unit-norm clipping for the reader group and the selector. In each joint update, recompute every feasible pair's terminal prediction using the current reader, propagate cost through every earlier deletion using the current policy, and differentiate the same stochastic expected loss through the predictor and selector together. The larger table call budget of joint optimization is an explicit cost. The C0 selector-only arm and the joint arms share updates but differ in compute. Joint empty matches predictor and adapter updates while eliminating history. The alternating C2 condition also changes the reader query mixture and serves only as a descriptive comparison.

## Interpretation

Measure A5 and A7 minus A4, A5 minus its matched empty adapter, A7 minus joint empty, A7 minus joint adapter, and each learned selector versus FIFO, uniform reservoir, first-two, first-and-latest and max-distance retention with the same reader. Mask and swap the learned histories at the same timestamps. Reuse the family-grouped 95% intervals conditional on fixed seeds. A negative difference favors the first method. A loss reduction confined to an empty-history control cannot establish improved use of historical evidence. Check all eligible simple retention contrasts before attributing an effect to learning a policy. Distinguish architecture, optimization and context changes when interpreting differences. These findings apply to forecast error on the recorded behavior law.

