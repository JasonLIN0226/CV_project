# Prospective PushT test · Content helps at the final query and hurts earlier

**The four-part terminal criterion failed.** The unchanged two-slot system improved mean final MSE by 8.38% against the frozen recent-only model. Both plain differences favored retention, but neither comparison established the prespecified minimum 5% improvement. Masking the two slots or replacing their content increased the final loss. Twenty frames earlier, the loss was **12.14% higher** than recent-only. The earlier harm exceeded the separate tolerance.

| Paired comparison, two slots minus reference | Final MSE difference [95%] | Earlier MSE difference [95%] |
|---|---:|---:|
| Frozen recent-only model | −0.0472 [−0.0760, −0.0139] | +0.0889 [+0.0723, +0.1064] |
| Equally trained empty adapter | −0.0484 [−0.0773, −0.0148] | +0.0744 [+0.0584, +0.0910] |
| Same model, content and slot metadata masked | −0.0915 [−0.1234, −0.0593] | +0.0399 [+0.0229, +0.0583] |
| Same timestamps, alternative sibling images | −0.2457 [−0.2894, −0.1995] | −0.0002 [−0.0035, +0.0034] |
| Full-forecast imitation selector | −0.00002 [−0.0167, +0.0149] | +0.0012 [−0.0041, +0.0072] |

[All arms and threshold tests](replication/results.md) · [Fixed analysis plan](plan.md) · [Manifest](candidate.json) · [Internal review](approval.json)

## What the system learned

The final loss depends on **which episode** supplied the retained frames. A change of sibling keeps the timestamps and planned controls intact. At the earlier query the same intervention had little measurable effect, while masking helped. This motivates a separate [matched adapter experiment](../acquisition_adaptation_20261213/protocol.md) on the original development split. The frozen system used full histories during adapter training and just two historical observations at deployment. These results concern future feature errors in a marked simulator, with no direct evidence about physical control or other pretrained models.

The observed-future and imitation selectors chose the exact same pair at the final query in only 102 of 288 trajectory–seed combinations. They shared one frame in 144 and neither in 42. The two methods can give nearly equal aggregate error despite choosing different histories. Per-seed terminal differences were −0.00768, +0.01538 and −0.00777. The overlap counts are descriptive and correlated within families. The bootstrap keeps the three siblings and three seed pairs together in each of 32 families.

## Execution

All first 32 consecutive families qualified, zero rejected. The 96 episodes included 7,035 frames and 6,939 actions. Each of the three stages completed once on Torch.

| Stage | Job | Device | Elapsed |
|---|---:|---|---:|
| [Collection](replication/collect.json) | 26494045 | cs606 | 49 s |
| [Encoding](replication/extract.json) | 26494047 | gh131, H200 | 131 s |
| [Projection and inference](replication/cpu_replay.json) | 26494441 | cs612, Xeon Platinum 8592+, 8 then 4 threads | 28 s |

The original score reservation 26494051 was cancelled before it ran. Its replacement used the same mandatory CPU model, runtime and thread settings. No redraws or model updates occurred. The original evaluation families remain untouched. The [independent audit](../../scripts/aggregate_results/acquisition_fresh_audit.py) verifies the receipt chain, [outcome digest](replication/outcomes.json), matching, every required interval and seven descriptive contrasts at both clocks. [Audit output](audit.json) includes call counts. See also the prior [selector fitting costs](../acquisition_transfer_20261212/results.md#incremental-fitting-and-deployment-costs) and [imitation fit](../acquisition_imitation_20261212_matched/results.md).
