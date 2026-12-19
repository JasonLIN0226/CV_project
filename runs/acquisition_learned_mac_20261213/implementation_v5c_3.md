# Complete implementation check · Distractors

[Paired data](implementation_v5c_3.json) · [Mac protocol](protocol.md) · [H200 protocol](../acquisition_learned_20261213/protocol.md)

3 of 3 seed pairs. Δ is greedy forecast MSE after observed-future training minus full-prefix imitation, both from a shared random start with mixed training. Negative Δ favors observed futures. The interaction subtracts the H200 Δ from the Mac Δ within each episode and seed.

| Evaluation | H200 Δ [95%] | Mac Δ [95%] | Interaction [95%] |
|---|---:|---:|---:|
| Greedy mixed | +0.003234 [-0.002699, +0.009389] | -0.002759 [-0.009871, +0.004283] | -0.005993 [-0.015010, +0.002785] |
| Greedy earlier | -0.001650 [-0.004807, +0.001434] | -0.001648 [-0.005845, +0.002582] | +0.000003 [-0.005337, +0.004995] |
| Greedy final | +0.008119 [-0.002398, +0.019325] | -0.003870 [-0.018355, +0.010076] | -0.011989 [-0.029358, +0.004573] |

| World model / selector | Mixed H200 Δ | Mixed Mac Δ | Interaction | Changed final pairs of 96, observed / imitation |
|---|---:|---:|---:|---:|
| 29 / 127 | +0.005466 | -0.005815 | -0.011280 | 66 / 68 |
| 43 / 149 | -0.003864 | -0.004912 | -0.001048 | 59 / 46 |
| 17 / 113 | +0.008101 | +0.002450 | -0.005651 | 68 / 58 |

Mixed averages final and mean earlier error equally, each using +6 and +12. The 20,000 paired bootstrap draws resample the same 32 development families after averaging three siblings and matched seeds within family. These exploratory intervals condition on the fits.

CPU rescoring of the saved final pairs differed by at most 8.17e-07 MSE. Earlier scores come from the recorded greedy trajectories. H200 checkpoint hashes are reported by the cluster job. Mac checkpoints were verified locally.

H200 uses PyTorch 2.5.1+cu121. Mac uses PyTorch 2.7.1 with MPS training and CPU scoring. Recurrence batching also differs. The interaction cannot isolate hardware. An interval containing zero does not establish equivalence.
