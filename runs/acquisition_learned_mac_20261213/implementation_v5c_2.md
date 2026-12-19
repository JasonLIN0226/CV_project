# Interim implementation check · Distractors

[Paired data](implementation_v5c_2.json) · [Mac protocol](protocol.md) · [H200 protocol](../acquisition_learned_20261213/protocol.md)

2 of 3 seed pairs. Δ is greedy forecast MSE after observed-future training minus full-prefix imitation, both from a shared random start with mixed training. Negative Δ favors observed futures. The interaction subtracts the H200 Δ from the Mac Δ within each episode and seed.

| Evaluation | H200 Δ [95%] | Mac Δ [95%] | Interaction [95%] |
|---|---:|---:|---:|
| Greedy mixed | +0.000801 [-0.006079, +0.007545] | -0.005363 [-0.014722, +0.003444] | -0.006164 [-0.017921, +0.004231] |
| Greedy earlier | -0.000857 [-0.004711, +0.002862] | -0.002841 [-0.007890, +0.002254] | -0.001985 [-0.008403, +0.003945] |
| Greedy final | +0.002458 [-0.010042, +0.014991] | -0.007885 [-0.025921, +0.008999] | -0.010343 [-0.033633, +0.009658] |

| World model / selector | Mixed H200 Δ | Mixed Mac Δ | Interaction | Changed final pairs of 96, observed / imitation |
|---|---:|---:|---:|---:|
| 29 / 127 | +0.005466 | -0.005815 | -0.011280 | 66 / 68 |
| 43 / 149 | -0.003864 | -0.004912 | -0.001048 | 59 / 46 |

Mixed averages final and mean earlier error equally, each using +6 and +12. The 20,000 paired bootstrap draws resample the same 32 development families after averaging three siblings and matched seeds within family. These exploratory intervals condition on the fits.

CPU rescoring of the saved final pairs differed by at most 8.17e-07 MSE. Earlier scores come from the recorded greedy trajectories. H200 checkpoint hashes are reported by the cluster job. Mac checkpoints were verified locally.

H200 uses PyTorch 2.5.1+cu121. Mac uses PyTorch 2.7.1 with MPS training and CPU scoring. Recurrence batching also differs. The interaction cannot isolate hardware. An interval containing zero does not establish equivalence.
