# Local GPU replication of the PushT target comparison

[Development protocol](protocol.md) · [Matched H200 study](../acquisition_learned_20261213/README.md) · [Existing staged inputs](../acquisition_crossover_local_20261212/assets.json)

The two selectors have the same initial weights and optimizer order. At each prediction time the observed-future arm uses the error against what happened. The imitation arm measures the distance to the full history forecast. Each selector trains through its own later memory decisions. Both use the same frozen A6 world model. No adapter is updated.

## Complete replication

**All 12 fits finished on the Apple GPU by 8:10 p.m. Eastern on December 13.** The paired clean result favored output imitation for the equally weighted average. On distractors neither training target had a clear advantage. Both findings agree with the H200 comparisons on the same families.

| Observed minus imitation, greedy mixed MSE | Mac [95%] | H200 [95%] | Mac difference minus H200 difference [95%] |
|---|---:|---:|---:|
| [Clean](implementation_v5b_3.md) | +0.03319 [0.02020, 0.04642] | +0.03561 [0.02150, 0.04918] | −0.00242 [−0.01240, +0.00815] |
| [Distractors](implementation_v5c_3.md) | −0.00276 [−0.00987, +0.00428] | +0.00323 [−0.00270, +0.00939] | −0.00599 [−0.01501, +0.00279] |

On [clean PushT](results_v5b_3.md), observed-future training improved earlier MSE by 0.03864 [0.02015, 0.05561] but lost 0.10503 [0.08169, 0.12687] at the final query. Imitation had lower mixed error for each of the three seed pairs. [CPU replay](identity_v5b_3.md) recovered all 576 final selections and verified scores at 13,716 episode queries. The two methods differed in 98.8% of mixed-weighted retention decisions. On this sample moving away from the dense forecast cost more than correcting its residual errors recovered.

The twelve fits used 16,200 updates and about 4.40 hours of training time, excluding data preparation and evaluation. The maximum absolute CPU versus MPS gradient discrepancy on the verified batches was below 1.2 × 10⁻⁷. The Apple comparison tests the random start only. The [supervised-start results](../acquisition_learned_20261213/verified.md) were obtained separately on H200. No new physical families were added.

## First matched pair

On [distractors, world model 29 and selector 127](results_v5c_1.md), the final two stored observations differed on 72 of 96 trajectories. Mixed forecast MSE was 0.66244 for observed-future training and 0.66826 for imitation. The paired difference was −0.00582 [−0.01633, +0.00432]. The earlier and final differences also included zero. Both policies had 329,985 parameters and made 1,350 updates. Training took 1,624 and 1,673 seconds, respectively, concurrent with other work.

## Execution

On December 13, the first attempt stopped during CPU table preparation before any update to correct the source file keys. Two modules share a filename. The new receipts use repository-relative paths for all modules. The restarted run began at 3:22 p.m. Eastern. Both training tables cover 138,393 query times. Each recomputes 60,455,316 legal pair forecasts and checks 138,393 recent pairs. Imitation also requires 138,393 full-prefix reference forecasts. Verification adds 60 pair forecasts and 12 full references for imitation, plus 2,880 shared recent-pair checks when loading the model. The largest discrepancy in the first 60 decoded imitation checks was 0.000000477. Loss and gradient checks passed on three real training trajectories per arm.

The Mac uses PyTorch 2.7.1. CPU computation prepares training costs and evaluates the final checkpoints. The Apple GPU trains all policies with unsupported-operation fallback disabled. A shared lock serializes GPU access with the [delay experiment](../acquisition_delay_local_20261213/protocol.md). This is a check on reproducibility across hardware using the original 32 development families. The primary H200 estimates remain separate.

From the repository root, the [training launcher](../../scripts/train_scorer/acquisition_learned_mac.sh) accepts task IDs in the order shown below. Pass only IDs without completed reports when resuming. Completed arm checkpoints are checked before reuse. The [report script](../../scripts/aggregate_results/acquisition_learned_mac.py) also accepts a prefix of the three seeds for interim results.

```bash
bash scripts/train_scorer/acquisition_learned_mac.sh 3 5 1 2 4 0
PYTHONPATH=src:. OMP_NUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_learned_mac.py --version v5c --seeds 29 43 17
PYTHONPATH=src:. OMP_NUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_learned_mac.py --version v5b --seeds 29 43 17
```

## How different are their forecasts?

The [first descriptive replay](identity_v5c_1.md) checked every eligible query on the original development episodes. Full history was more accurate at the final query and less accurate on earlier queries than either selected pair on average. The observed-future selector moved slightly farther away from the full prediction while moving in the direction of correcting its errors. The combined difference remained inconclusive. This analysis was added after seeing the first matched result. It uses saved fits only.

## Completed distractor comparison

[Three matched starts](results_v5c_3.md) · [Greedy replay](identity_v5c_3.md) · [Implementation sensitivity](implementation_v5c_3.md)

Observed-future training gave a mixed error of 0.66481 and imitation 0.66757 on the Mac. The paired difference was −0.00276 [−0.00987, +0.00428]. On the H200 it was +0.00323 [−0.00270, +0.00939]. The difference between these effects was −0.00599 [−0.01501, +0.00279]. The sign of the point estimate changed. Neither implementation established a target advantage on distractors.

A CPU replay recovered every final pair in the Mac study and reproduced the per-episode scores within 0.00000067. The selectors chose different pairs 67.6% of the time under the mixed query weights. Disagreeing about which frames to keep did not produce a clear average difference in forecast quality. Devices, PyTorch builds and recurrence batching differ. The analysis cannot attribute variation to hardware alone.
