# Interim implementation check · Distractors

[Paired data](implementation_v5c_1.json) · [Mac protocol](protocol.md) · [H200 protocol](../acquisition_learned_20261213/protocol.md)

1 of 3 seed pairs. Δ is greedy forecast MSE after observed-future training minus full-prefix imitation, both from a shared random start with mixed training. Negative Δ favors observed futures. The interaction subtracts the H200 Δ from the Mac Δ within each episode and seed.

| Evaluation | H200 Δ [95%] | Mac Δ [95%] | Interaction [95%] |
|---|---:|---:|---:|
| Greedy mixed | +0.005466 [-0.004630, +0.016311] | -0.005815 [-0.016326, +0.004317] | -0.011280 [-0.025673, +0.001944] |
| Greedy earlier | +0.000751 [-0.003971, +0.005343] | -0.003317 [-0.010114, +0.003947] | -0.004068 [-0.012975, +0.004070] |
| Greedy final | +0.010181 [-0.008244, +0.030304] | -0.008312 [-0.027655, +0.010150] | -0.018493 [-0.045879, +0.006639] |

| World model / selector | Mixed H200 Δ | Mixed Mac Δ | Interaction | Changed final pairs of 96, observed / imitation |
|---|---:|---:|---:|---:|
| 29 / 127 | +0.005466 | -0.005815 | -0.011280 | 66 / 68 |

Mixed averages final and mean earlier error equally, each using +6 and +12. The 20,000 paired bootstrap draws resample the same 32 development families after averaging three siblings and matched seeds within family. These exploratory intervals condition on the fits.

CPU rescoring of the saved final pairs differed by at most 8.17e-07 MSE. Earlier scores come from the recorded greedy trajectories. H200 checkpoint hashes are reported by the cluster job. Mac checkpoints were verified locally.

H200 uses PyTorch 2.5.1+cu121. Mac uses PyTorch 2.7.1 with MPS training and CPU scoring. Recurrence batching also differs. The interaction cannot isolate hardware. An interval containing zero does not establish equivalence.
