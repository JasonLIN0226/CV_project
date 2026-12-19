# PushT development | reader coadaptation

## Fixed before inspecting development losses

Start only after the shared-reader acquisition comparison passes input, pair-cost and policy-derivative checks. Use the same two variants and fixed reader–selector pairs. All comparisons start from the same A0 backbone, A2–A4 residual adapter, and A4 selector for that pair. Keep the backbone and train-only preprocessing fixed. Reuse the same 960 training and 32 development families, preserve all earlier artifacts and leave confirmation untouched.

A separate, read-only diagnostic uses the first and last annotated cue timestamps in **development only**. The supervised label remains the observed latent at +6 and +12. Compare these privileged slots, a same-age incorrect history, masked slots and the actual greedy slots under the initial reader. Quantify the fraction of matched sibling target differences representable by the output basis, the distances between projected cue observations, and the best attainable two-slot readout by minimizing over all feasible pairs with hindsight. These latter diagnostics use extra information and supply no supervision or initialization.

## Matched updates

* C0 holds the shared reader fixed and continues training the selector.
* C1 trains the adapter on a fixed equal-probability mixture of FIFO and two uniform reservoir slots.
* C2 trains it on trajectories drawn from the current stochastic selector, temperature 1. Only memory decisions are on-policy.
* Adapter-only updates the adapter from samples of the initial fixed A4 selector. This intentionally removes subsequent selector optimization and sits outside the matched selector comparison.

Run three rounds. At the start of each, freeze the current selector. For each of ten adapter epochs see every training episode once, paired across C1, C2 and adapter-only. Each episode provides both its terminal query and the control query twenty frames earlier. Compute one equally weighted update per minibatch of 64 episodes on the original mean standardized 5,120-dimensional +6 and +12 prediction MSE. Use the original frozen recent predictions, the same residual architecture, the same minibatch order and a fresh AdamW optimizer in each round, learning rate 0.0001, weight decay 0.0001 and gradient norm limit 1. C1 and C2 always receive two slots and use no privileged inputs. Use fresh causal histories every epoch. Derive both clocks by continuing each sampled memory trajectory forward. Check that the control targets are sibling-invariant on both splits using a separate validation of the construction.

Freeze the adapted reader and recompute all terminal pair costs for C1 and C2. Reuse the unchanged A4 table only for C0. Continue exact terminal-risk training on all decisions for ten epochs per round in C0, C1 and C2. Use the same minibatch order, fresh AdamW at 0.001, weight decay 0.0001, batch 64 and gradient norm limit 1. Fixed temperature 1. Compare only prespecified checkpoints. Report the third round, with rounds 1 and 2 documenting the path. The adapter-only control needs no action costs because its selector is fixed. End-to-end joint updates are outside this first shared-backbone study.

## Readouts and falsification

Assess each adapter first on common histories from the initial greedy selector and on masked, FIFO and uniform random inputs, then with its own greedy selector. A separate post-fit process compares the common histories against oracle cue slots and visually matched incorrect memories (a different sibling from the same family at the identical timestamps, where available). Report paired terminal and early errors, informative-minus-masked cost, and masked and incorrect-content gaps. Same-age swaps across families are a separate intervention from visually similar sibling substitution. Use 20,000 paired bootstrap resamples over physical families with siblings and three fixed seed pairs kept together.

The primary comparison is C2 minus C1 on terminal MSE with each method's own greedy selector. A negative upper 95% endpoint would support a gain from selector-specific adaptation under the tested schedule. Equal gains over C0 do not isolate a policy-specific benefit. Also compare C2 minus C1 on the early common-memory penalty relative to empty memory, and separately on the early cue penalty. Claim a reduced penalty without worse terminal error only if both contrast intervals favor reduction or no increase. Intervals crossing zero are inconclusive. These mechanism tests do not determine closed-loop success.


### Additional diagnostic

The first training log showed a large gap between the full-history and two-slot training losses. Before the first development readout, add a post-hoc check of the full-history adapter when restricted to pairs. This tests whether a reader trained on dense access can exploit only two historical frames. Keep A4’s original deployed paths fixed. A6-restricted sees an out-of-distribution number of frames, and the A4 scorer was trained using the diverse shared adapter, so the cross-check cannot establish a new selector ranking. Diagnostic scoring checks CPU and original accelerator paths separately and uses the original deployed indices for common-input comparisons.

### Execution overlap

After the first complete A comparison passed its numerical checks, release each C job only when its own A task succeeds. This overlaps independent variant/seed pairs. No coadaptation can alter another ongoing comparison. The new C artifacts are separate, the starting reader and selector remain unchanged, and the C report still depends on all paired controls and diagnostics.
