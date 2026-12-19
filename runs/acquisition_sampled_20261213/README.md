# Exact versus sampled policy gradients for retained PushT histories

[Design](protocol.md) · [Training](../../scripts/train_scorer/acquisition_sampled.py) · [Report](../../scripts/aggregate_results/acquisition_sampled.py) · [Mac fallback](../acquisition_sampled_mac_20261213/protocol.md)

In both arms, each memory decision receives the weighted prediction errors from that query to the end of the trajectory. Both train under their own later decisions. Exact DP sums over all possible future kept pairs. REINFORCE draws 16 paths for each history, then compares each path's remaining cost to the mean of the other 15 at the same time. The arms share the same observed costs, initialization within each comparison, last checkpoint rule, training order and network evaluations. Sampling here measures gradient quality when both approaches score the same candidate sets. It cannot establish the speed of an implementation that skips unvisited sets.

[Complete H200 results and verification](verified.md) · [First 16 controls](extended.md) · [Matched 17th control](../acquisition_mixed_start_20261213/README.md) · [Mac results](../acquisition_sampled_mac_20261213/verified.md)

## Execution

[Four local and cluster tests](test-26510041.log) checked the exact expected gradient across a small complete tree, action probabilities, zero contribution of padded steps, and propagation of later costs to earlier decisions. The H200 study uses array 26510042. Report 26510182 depends on that array and the [verified H200 controls](../acquisition_learned_20261213/verified.md). Both cases use 110,094,291,763,200 selector linear multiply-accumulates during optimizer updates. The sampled arm uses two extra non-update passes for gradient verification. Table checks, sampling and optimizer work remain separate from that count.

The [Slurm launcher](../../torch/acquisition_sampled.sbatch) accepts `test`, `fit` for array indices 0 through 5, and `report --seeds 3`. The [independent audit](../../scripts/aggregate_results/check_acquisition_sampled.py) runs on the synchronized JSON receipts. Mac results are separate. No new robot interaction or confirmation data enter this experiment.
