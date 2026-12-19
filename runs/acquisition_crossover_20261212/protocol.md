# PushT transfer of B2b to a frozen world model trained without cue labels

This development study asks whether the [B2b crossover](../optimization_crossover_20261212/protocol.md) transfers after removing the original privileged preprocessing and cue-selected training histories. The motivating result was a larger final-MSE advantage of exact DP over continued supervision with mixed feedback after a final-only start. The strongest evidence would include an improvement over the unchanged start on the combined loss as well.

## Freeze before fitting

Use the [A6 transfer model](../acquisition_transfer_20261212/protocol.md), its exact input basis, output basis, ordinary observations, recent-only backbone and full-history residual adapter. The world model remains frozen throughout. It trained with access to the full archive and receives only two historical slots here. This is a distribution shift. Keep four recent observations, the same causal action inputs and prefix scorer. The previous no-history control, full archive and simple rules are [reported separately](../acquisition_transfer_20261212/results.md).

Use the three existing neutral world-model and selector seed pairs (17, 113), (29, 127), (43, 149) on clean v5b and distractor v5c. Each pair runs all arms on one H200. Give every arm the same all-clock table and hardware within a pair. Train on the same 2,880 trajectories. Reconstruct +6 and +12 targets from ordinary observations at **every** forecast query, using existing training-only projections. Validate terminal agreement with the frozen A6 table. Keep development inputs, cue information and private files inaccessible during fitting. Keep all 32 reused development families separate from training. No new confirmation or control evaluation is authorized here.

## Eight continuations and two unchanged starts

At every decision, average the standardized full-feature MSE at horizons +6 and +12. Terminal feedback uses the last query. Mixed assigns 50% to that final query and 50% uniformly to all earlier decisions in the trajectory. Train the two starts from scratch with these respective labels following the [neutral warm-start protocol](../acquisition_warm_20261212/protocol.md). A fixed-survivor label sums weighted costs from the present decision onward while preserving the chosen pair forever. Center and standardize the three candidate costs per state, floor the standard deviation at 0.000001 and apply softmax to their negatives.

Within each start, copy the saved tensors to four continuations. For each feedback schedule, compare continued cross entropy (CE) to exact policy optimization (DP). Recompute both CE labels on the exact same state tensors within a start, preserving the rollout and shuffle order. DP differentiates through all feasible histories and the current selector's future probabilities. Use fixed temperature one, 30 epochs, 1,350 blocks of 64 episodes, norm clipping at one and the same batch order across starts and feedback. All continuations use fresh AdamW, learning rate 0.001 and weight decay 0.0001. Match CE's additional forward and backward selector linear MACs to the nearest pool, following B2a. CE uses batches of 1,024 and no clipping, truncating the last one. Keep the final checkpoints. Check the world-model weights and the frozen inputs and report actual steps and timing. Equal selector linear MACs allow different wall time, state weighting and optimizer work.

### Hardware control added before crossover fitting

The original A6 cold fits included RTX6000 and H200 hardware. Refit the random-start, terminal-feedback DP arm on each crossover task's H200 with the identical optimizer, padded graph and minibatch schedule as the terminal-start terminal-feedback DP arm. This secondary warm-minus-cold contrast equalizes DP updates. Warm DP still receives additional supervised fitting. Only the CE versus DP continuations match additional selector linear MACs after an identical supervised start.

## Decision rule

The primary endpoint is final greedy MSE. For each start and schedule report G = CE − DP and both unchanged-start contrasts. Positive G favors DP. Report mixed-minus-terminal changes in G within each start, mixed-minus-terminal start effects within each objective, averages and interaction. Evidence for transfer of the historical pattern requires a positive interval for G under mixed feedback from a final-only start, a positive interval for the change in G across objectives from that start, and a negative interval for that feedback effect at the mixed start minus the final start. Judge each variant separately. Check early and equally weighted mixed losses, stochastic final forecasts, and post-fit cue retention. A final gain without a mixed gain may be a shift in the trade-off. A start effect can also reflect different state pools. A failed or inconclusive contrast does not establish equivalence.

Average all three siblings and seed pairs inside each physical family. Draw 20,000 paired family bootstrap samples with seed 65433, using percentile 95% intervals conditional on the fitted seeds. Report per-seed effects. These are exploratory intervals without multiplicity adjustment. The reference outcomes were already known when this transfer was designed.

## Torch execution

Use [the Slurm job](../../torch/acquisition_pusht_crossover.sbatch) with CPU array 0–3 for `pack` (training and development targets by variant), CPU `check`, H200 array 0–5 for `fit` (clean and distractors alternating within seed), then CPU `report` after all fit receipts are present. All fits, costs and selected pairs are generated without cue information. Post-fit scoring may use cue timestamps only as a diagnostic. Preserve the original experiments and all completed receipts.
