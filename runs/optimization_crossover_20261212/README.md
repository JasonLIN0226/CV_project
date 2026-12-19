# PushT · Does the RL gain depend on the starting selector or on feedback?

[Design and paired analysis](protocol.md) · [Prior comparison](../optimization_continue_20261212/README.md)

**The largest RL advantage comes from the stronger final-only starting selector.** A weaker mixed checkpoint cannot explain the pattern on its own. Under mixed feedback, exact DP preserves more of the final prediction accuracy the selector already had. Continued supervision improves early predictions more, at a larger cost to the final prediction.

[Full paired results](cross_both_omit.md) · [Rebuilt checkpoint sensitivity](cross_both.md) · [Repeatability check](repeatability.md)

## Does switching to RL help?

The entries are greedy final MSE under continued cross-entropy (CE) minus final MSE under exact DP. **Positive favors DP.** Each starting checkpoint branches into both feedback schedules and both training rules. All use the same frozen world model and matched additional selector linear compute. The mixed objective weights final and mean earlier forecasts equally.

| Supervised start | Fine-tuning feedback | Clean [95%] | Distractors [95%] |
|---|---|---:|---:|
| Final-only | Final-only | −0.00036 [−0.00364, +0.00256] | −0.00496 [−0.01009, −0.00019] |
| Final-only | Mixed | **+0.15041** [+0.12378, +0.17785] | **+0.07128** [+0.05345, +0.09062] |
| Mixed | Final-only | −0.00284 [−0.00574, −0.00035] | −0.00096 [−0.00815, +0.00572] |
| Mixed | Mixed | +0.00192 [−0.00546, +0.00986] | **+0.02636** [+0.01586, +0.03766] |

Starting from final-only supervision, switching to mixed feedback increases the DP advantage by 0.15078 on clean sequences and 0.07624 with distractors. From a mixed start the corresponding changes are 0.00476 and 0.02733. The interaction, defined as the second change minus the first, is −0.14602 [−0.17465, −0.11810] on clean trajectories and −0.04891 [−0.07012, −0.02897] with distractors. The feedback effect depends on the start.

## What accounts for the gap?

**Final-only start, mixed fine-tuning.** On clean PushT, final error starts at 0.41661. DP ends at 0.41565 and CE at 0.56606. DP keeps the cue 98.38% of the time and CE 33.45%. CE achieves lower early error (0.76850 versus 0.91164). The large final gap accompanies an uncertain advantage on the combined objective. Both methods also show this early versus final trade-off with distractors. There, DP keeps the cue 98.70% of the time versus 67.32% for CE. The final accuracy of DP is close to the starting policy in both renderings.

**Mixed start, mixed fine-tuning.** With distractors, DP improves final MSE from 0.42041 to 0.40330, a reduction of 0.01711 [0.00692, 0.02770]. CE ends at 0.42967. Earlier predictions worsen under DP compared with both the starting selector and CE. On clean trajectories the DP advantage remains uncertain. See the repeatability check below.

**Final-only fine-tuning.** Both methods recover much of the weaker mixed start's lost final accuracy. On clean sequences CE moves from 0.51470 to 0.41519 and DP to 0.41803. The room for improvement is real, and both methods can exploit it.

## Does DP improve the mixed objective itself?

These are reductions in greedy 50/50 mixed MSE under mixed fine-tuning. Positive favors DP. The intervals against the unchanged start come from the [paired family estimates](cross_both_omit.json).

| Rendering | Start | CE − DP [95%] | Unchanged start − DP [95%] |
|---|---|---:|---:|
| Clean | Final-only | +0.00363 [−0.01479, +0.02117] | +0.00492 [+0.00128, +0.00886] |
| Clean | Mixed | +0.00317 [−0.00203, +0.00888] | +0.00248 [−0.00294, +0.00867] |
| Distractors | Final-only | **+0.01005** [+0.00195, +0.01796] | **+0.02168** [+0.01391, +0.02971] |
| Distractors | Mixed | +0.00415 [−0.00172, +0.00947] | +0.00276 [−0.00274, +0.00817] |

The strongest evidence for a better trade-off comes from distractors after final-only pretraining. DP lowers early MSE from 1.13190 to 1.08329 while final MSE moves from 0.38292 to 0.38816. CE lowers early MSE further to 1.03212 but increases final MSE to 0.45945. Only this condition shows a clear reduction in mixed MSE against both controls. This result concerns prediction on reused development families. It does not establish control success or isolate the role of temporal credit from the change in state coverage and training loss.

## Coverage

All 72 DP fits finished and passed the epoch-zero tensor check. The 72 supervised endpoints combine 36 verified B2a continuations with 36 new fits on the same pools with the alternative targets. The primary comparison uses nine world model × selector seed pairs on clean PushT and eight with distractors. World model 29 with selector 17 is excluded throughout the distractor grid because its original final-only start could not be replayed. Including its rebuilt start gives mixed-feedback final MSE gains of 0.07295 and 0.02720 from final-only and mixed starts respectively. The conclusions hold.

Each 95% interval comes from 20,000 paired resamples of 32 physical families, averaging siblings and the matched seed pairs within each family. Intervals condition on fitted policies, with no adjustment for multiple comparisons. The start factor includes different supervised training pools, so it cannot identify the effect of initial MSE alone.

## Supervised control

On [clean PushT, all nine seed pairs](cross_v5b_ce.md), changing only the CE targets from final-only to mixed lowers early MSE by 0.15245 from a final-only start and 0.15078 from a mixed start. Final MSE rises by 0.14820 [0.12085, 0.17644] and 0.10470 [0.08180, 0.12711], respectively. Under final-only CE, both starts retain the cue in every episode. Mixed CE reduces retention to 33.4% and 55.9%.

On [PushT with distractors, eight matched seed pairs](cross_both_omit_ce.md), the switch to mixed CE likewise lowers early MSE by 0.09668 from the final-only start and 0.06578 from the mixed start. It raises final MSE by 0.07810 and 0.04170 respectively. The schedule therefore changes the balance of early and late prediction accuracy even from identical weights.

## Repeatability of the earlier finding

The [matched rerun audit](repeatability.md) uses the same two frozen world models, selector seeds and pair exclusions as the earlier B2a report. The original L40S and new H200 runs start from identical supervised weights and use the same CE results. The initial greedy scores agree exactly. CPU rescoring leaves the per-episode final MSE unchanged. Each number below is CE minus DP, so a positive value favors DP.

| Start and feedback | Clean, earlier → repeat | Distractors, earlier → repeat |
|---|---:|---:|
| Final-only | +0.00009 → +0.00038 | −0.00342 → −0.00356 |
| Mixed | +0.01430 → −0.00576 | +0.02777 → +0.03272 |

The clean mixed-start advantage failed to reproduce. The change was −0.02006 [−0.03175, −0.00950]. Treat that original gain as unstable. Both mixed-start runs favor DP with distractors. Hardware and execution varied together, so the check cannot attribute the difference specifically to GPU type.

## Run record

| Step | Torch jobs | Coverage |
|---|---|---|
| Supervised relabeling and continuation | 26426776, 26427151, 26427152, 26427207 | Array indices 12, 25, 30 and 35 first failed record verification. All four retries reproduced the reference training records byte for byte. |
| Exact DP | 26427205 | Each of 18 jobs fits both objectives from both starts on the same H200. |
| Score and verify initial tensors | 26427206 | One CPU job per completed DP task |
| Reports | 26427509, 26429230, 26429345, 26427511, 26427512 | CE alone, [first world model](first_both.md), [first two world models](interim_both_omit.md), primary grid and rebuilt sensitivity |
| Repeatability | 26430046 | Compare the previously reported B2a seed pairs with their B2b reruns |
| Clean checks | 26428010, 26428125 | CE across all world models and the first paired world model |
| Tests | 26427554 | Six tests passed, including explicit trajectory enumeration for both objectives and a check of the paired analysis |

The original B2a comparison uses L40S for DP. B2b repeats its diagonal cells on H200 to keep the hardware constant throughout this comparison. The CPU timing probe (26426888) only measured five updates. Its weights are excluded. The first attempt to aggregate world model 17 (26427510) stopped because CE index 22 was still training. The rerun followed its successful completion.
