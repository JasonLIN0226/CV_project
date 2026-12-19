# Motion A5 and A7 development extension

This is a follow-up chosen after observing A0–A4. All results are exploratory. The reader, selector and development families, raw targets, optimizer batch size, clocks, episode weights, three-by-three seed grid, greedy deployment and paired family bootstrap remain those in [the original development plan](protocol.md). Only the previously sanitized tensors are loaded in fitting. No further preprocessing. No selection on diagnostic labels or development performance.

## A5

Start from the exact same frozen A0 model for each reader seed. The 256-unit intermediate features of its recent predictor give two horizon-conditioned queries. A four-head attention block reads the historical tokens and an always-available null token. A zero-initialized output layer predicts residuals in the original neutral target basis. Fit an independent A5-empty copy with the same initial weights, updates, recent observations and target order, but always masked historical slots. Fit the common A5 adapter with the exact same mixture of contexts, dropout and 60-epoch schedule used for the residual adapter. Freeze both copies. Retrain the same A4 selector from the same initial seed and order on A5's own terminal pair table. Use final weights.

Test whether this reader change reduces raw MSE relative to A4 on identical A4-selected memories, then compare systems with their own selectors. Compare A5 to its empty and masked controls, FIFO, random, full history, diagnostic cue pair and matched swaps. Lower raw feature error with higher decoded position error would leave physical improvement unsupported. Treat A5 as an architecture comparison. Parameter counts may differ.

## A7

Each arm starts from the A4 base, adapter and actor for that reader and selector seed. Keep the I-JEPA encoder and both PCA transformations fixed throughout. The recent MLP is the trainable temporal world model. No updates are made to the archived A checkpoints.

- Extra selector only. Continue exact risk optimization of the actor with both predictor components frozen.
- Adapter and selector. Update the residual reader and selector together with the temporal MLP frozen.
- A7. Update the temporal MLP, residual reader and selector together.

There are 120 simultaneous optimizer steps per arm. Each has 64 selector-fit trajectories, corresponding to 30 epochs, and 64 reader-fit trajectories, corresponding to 10 passes. Shuffle each data stream with independent fixed generators and pair the batches across arms. For every step form both gradients at the same pre-update weights. On selector-fit families, stop gradients through the current frozen-for-this-step reader's terminal pair losses and differentiate the complete expected loss through the stochastic policy. On reader-fit families, stop gradients through policy probabilities and differentiate the expected terminal loss through all terminal pair forecasts. This preserves the two disjoint fitting sets. It estimates two population gradients using different minibatches. It is not a single finite-sample loss over one shared batch. Recompute all counterfactual losses at every step. Keep reader-side forward and backward work as a discarded-gradient control when its parameters are frozen. Use AdamW, learning rate 0.0002 for the actor and 0.00005 for the reader, weight decay 0.01 and clip each parameter group's norm at one. Report the final checkpoint.

Compare A7 with the extra selector-only and adapter-plus-selector arms. These isolate updating reader weights and unfreezing the recent predictor under matched extra update counts. Compare native decisions and the same A4-selected histories. The A7 versus A4 difference alone includes extra training. Use raw error as primary and report decoded position separately. Require paired upper 95% bounds below zero for claims of lower risk. Intervals crossing zero are inconclusive. Log empirical runtime, parameter sizes, calls and fit updates. Use development families only and preserve all failures.
