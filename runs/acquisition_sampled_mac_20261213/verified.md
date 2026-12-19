# Does exact credit yield a better selector on the Mac?

**The 16-path estimate and exact DP were too close to distinguish on distractor forecasts.** The greedy mixed MSE difference was +0.00283 [−0.00253, +0.00833] for exact minus sampled. The exact selector kept a different final pair on 186 of 288 episodes across the three seed pairs. These are the same 96 episodes evaluated three times.

[Protocol](protocol.md) · [Scores by seed](results.md) · [Fit and replay checks](summary.json) · [Related H200 study](../acquisition_sampled_20261213/README.md)

Both methods assign later weighted costs to every earlier deletion along the selector's own future decisions. Exact DP integrates over the policy. The other estimator draws 16 paths per training history and uses each path's remaining cost relative to the average of the other 15. Both evaluate the full set of selector scores. This compares gradient estimation at matched linear compute and gives no estimate of how efficient sparse sampling might be. The study uses a shared random start within each pair and does not address supervised starts or control success.

## Local execution

The independent comparison started at 8:10 p.m. Eastern on December 13 because the H200 array remained incomplete when the prior Mac study finished. The three fits completed by 9:04 p.m. with 4,050 updates and 4,147,200 sampled paths. GPU operator fallback was disabled. The [launcher](../../scripts/train_scorer/acquisition_sampled_mac.sh) shares the same training loop as exact DP. Its generic epoch logs show the empirical sampled return for these fits.

The integrated tiny-tree reference gradient matched within 7.5 × 10⁻¹⁷. Paired GPU and CPU gradients agreed within 3.3 × 10⁻⁹ on the sampled training checks. Replaying all saved terminal pairs on the local CPU reproduced the recorded errors within 8.2 × 10⁻⁷. An independent recomputation from the per-episode scores reproduced the eight means and four paired intervals. The 32 development families are shared with the H200 study. Do not pool them as additional independent observations.
