# Complete implementation check · Clean

[Paired data](implementation_v5b_3.json) · [Mac protocol](protocol.md) · [H200 protocol](../acquisition_learned_20261213/protocol.md)

3 of 3 seed pairs. Δ is greedy forecast MSE after observed-future training minus full-prefix imitation, both from a shared random start with mixed training. Negative Δ favors observed futures. The interaction subtracts the H200 Δ from the Mac Δ within each episode and seed.

| Evaluation | H200 Δ [95%] | Mac Δ [95%] | Interaction [95%] |
|---|---:|---:|---:|
| Greedy mixed | +0.035610 [+0.021500, +0.049179] | +0.033194 [+0.020197, +0.046420] | -0.002416 [-0.012402, +0.008145] |
| Greedy earlier | -0.038755 [-0.054517, -0.021918] | -0.038637 [-0.055611, -0.020150] | +0.000118 [-0.010585, +0.011723] |
| Greedy final | +0.109975 [+0.085005, +0.134084] | +0.105025 [+0.081688, +0.126867] | -0.004950 [-0.025430, +0.016495] |

| World model / selector | Mixed H200 Δ | Mixed Mac Δ | Interaction | Changed final pairs of 96, observed / imitation |
|---|---:|---:|---:|---:|
| 29 / 127 | +0.045243 | +0.024208 | -0.021036 | 74 / 57 |
| 43 / 149 | +0.020862 | +0.029016 | +0.008154 | 63 / 51 |
| 17 / 113 | +0.040724 | +0.046359 | +0.005635 | 44 / 52 |

Mixed averages final and mean earlier error equally, each using +6 and +12. The 20,000 paired bootstrap draws resample the same 32 development families after averaging three siblings and matched seeds within family. These exploratory intervals condition on the fits.

CPU rescoring of the saved final pairs differed by at most 8.22e-07 MSE. Earlier scores come from the recorded greedy trajectories. H200 checkpoint hashes are reported by the cluster job. Mac checkpoints were verified locally.

H200 uses PyTorch 2.5.1+cu121. Mac uses PyTorch 2.7.1 with MPS training and CPU scoring. Recurrence batching also differs. The interaction cannot isolate hardware. An interval containing zero does not establish equivalence.
