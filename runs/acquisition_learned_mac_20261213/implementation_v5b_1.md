# Interim implementation check · Clean

[Paired data](implementation_v5b_1.json) · [Mac protocol](protocol.md) · [H200 protocol](../acquisition_learned_20261213/protocol.md)

1 of 3 seed pairs. Δ is greedy forecast MSE after observed-future training minus full-prefix imitation, both from a shared random start with mixed training. Negative Δ favors observed futures. The interaction subtracts the H200 Δ from the Mac Δ within each episode and seed.

| Evaluation | H200 Δ [95%] | Mac Δ [95%] | Interaction [95%] |
|---|---:|---:|---:|
| Greedy mixed | +0.045243 [+0.021989, +0.068784] | +0.024208 [-0.001762, +0.048737] | -0.021036 [-0.041832, -0.001259] |
| Greedy earlier | -0.018474 [-0.039183, +0.000623] | -0.034454 [-0.060987, -0.010443] | -0.015981 [-0.035653, +0.003398] |
| Greedy final | +0.108961 [+0.069620, +0.149785] | +0.082870 [+0.047549, +0.117721] | -0.026090 [-0.061641, +0.008051] |

| World model / selector | Mixed H200 Δ | Mixed Mac Δ | Interaction | Changed final pairs of 96, observed / imitation |
|---|---:|---:|---:|---:|
| 29 / 127 | +0.045243 | +0.024208 | -0.021036 | 74 / 57 |

Mixed averages final and mean earlier error equally, each using +6 and +12. The 20,000 paired bootstrap draws resample the same 32 development families after averaging three siblings and matched seeds within family. These exploratory intervals condition on the fits.

CPU rescoring of the saved final pairs differed by at most 5.57e-07 MSE. Earlier scores come from the recorded greedy trajectories. H200 checkpoint hashes are reported by the cluster job. Mac checkpoints were verified locally.

H200 uses PyTorch 2.5.1+cu121. Mac uses PyTorch 2.7.1 with MPS training and CPU scoring. Recurrence batching also differs. The interaction cannot isolate hardware. An interval containing zero does not establish equivalence.
