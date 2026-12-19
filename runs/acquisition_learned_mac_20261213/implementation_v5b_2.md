# Interim implementation check · Clean

[Paired data](implementation_v5b_2.json) · [Mac protocol](protocol.md) · [H200 protocol](../acquisition_learned_20261213/protocol.md)

2 of 3 seed pairs. Δ is greedy forecast MSE after observed-future training minus full-prefix imitation, both from a shared random start with mixed training. Negative Δ favors observed futures. The interaction subtracts the H200 Δ from the Mac Δ within each episode and seed.

| Evaluation | H200 Δ [95%] | Mac Δ [95%] | Interaction [95%] |
|---|---:|---:|---:|
| Greedy mixed | +0.033053 [+0.012649, +0.052166] | +0.026612 [+0.010470, +0.042176] | -0.006441 [-0.020603, +0.008697] |
| Greedy earlier | -0.045855 [-0.065462, -0.026702] | -0.051441 [-0.070713, -0.033680] | -0.005586 [-0.020422, +0.009878] |
| Greedy final | +0.111960 [+0.079161, +0.143924] | +0.104664 [+0.075286, +0.133585] | -0.007296 [-0.037096, +0.024812] |

| World model / selector | Mixed H200 Δ | Mixed Mac Δ | Interaction | Changed final pairs of 96, observed / imitation |
|---|---:|---:|---:|---:|
| 29 / 127 | +0.045243 | +0.024208 | -0.021036 | 74 / 57 |
| 43 / 149 | +0.020862 | +0.029016 | +0.008154 | 63 / 51 |

Mixed averages final and mean earlier error equally, each using +6 and +12. The 20,000 paired bootstrap draws resample the same 32 development families after averaging three siblings and matched seeds within family. These exploratory intervals condition on the fits.

CPU rescoring of the saved final pairs differed by at most 8.22e-07 MSE. Earlier scores come from the recorded greedy trajectories. H200 checkpoint hashes are reported by the cluster job. Mac checkpoints were verified locally.

H200 uses PyTorch 2.5.1+cu121. Mac uses PyTorch 2.7.1 with MPS training and CPU scoring. Recurrence batching also differs. The interaction cannot isolate hardware. An interval containing zero does not establish equivalence.
