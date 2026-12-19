# Why did the one-slot exchange help more than reserving a recent slot?

The [exchange](slots_paired.md) averages over which of two marked frames to retain. The [causal policies](recency_paired.md) have to choose. This post hoc analysis aligns the two interventions exactly on v5c with 192 new distractor steps.

| PaFu-KV policy | Cases | Causal minus original | Random choice minus original | Causal minus random choice [95%] |
|---|---:|---:|---:|---:|
| write | 261 | +0.00074 | -0.01437 | +0.01511 [+0.00204, +0.02854] |
| rescore | 225 | -0.00712 | -0.01632 | +0.00920 [-0.00268, +0.02148] |

Each case is one sibling and fit where the original PaFu-KV selector kept two marked frames. For every such case, causal reservation kept exactly one of the same two frames and the latest eligible input. The two alternatives therefore differ only in which of the two marked frames remains. The random-choice error is the average from keeping either one, with the latest frame always present. Positive deltas indicate higher error.

These conditional gaps use the paired 32-family bootstrap. All fits are held fixed. The conditioning uses marker timing and the original policy’s final slots. It is unavailable as an online rule. The remaining histories contribute to the all-episode comparison separately and need not have the same effect.
