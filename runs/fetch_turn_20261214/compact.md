# A three-bit estimate of how a package turns

**The new control reaches 62.49% success with feedback at tick six. The ten-point question remains open for arbitrary memory codes.** Even knowing the full physical state before acting achieves only 73.09% with the same 16 commands. The remaining margin is **10.60 percentage points [9.54, 11.74]**. The [local addressing bound](exact.md) applies under a narrower restriction on where information is stored.

## Eight interleaved stations with 24 persistent bits

The requested package, initial face and goal are unknown during the 64 writes. The controller updates one three-bit field when each calibration finishes. At delivery it can estimate the typical rotation of the requested face. A correction uses only the selected stroke’s measured displacement and yaw after six ticks. All comparisons use the same instrumented probes, public fixture reference, previously simulated actions and 30 mm / 10° criterion.

| Controller | Success [95%] | New corrected filter minus controller, points [95%] |
|---|---:|---:|
| Reactive, no stored probes | 50.51 [49.39, 51.64] | +11.98 [10.63, 13.28] |
| Original packed GRU, committed | 54.62 [53.52, 55.72] | +7.87 [6.68, 9.09] |
| Turning estimate, committed | 59.86 [58.25, 61.44] | +2.63 [1.98, 3.24] |
| Packed GRU with correction | 61.81 [60.63, 62.98] | +0.68 [−0.14, 1.49] |
| **Turning estimate with correction** | **62.49 [60.84, 64.07]** | — |
| Perfect state before acting | 73.09 [72.12, 74.04] | −10.60 [−11.74, −9.54] |

The new filter’s advantage over the [feedback-matched GRU](feedback.md) is inconclusive. The difference from the original GRU changes both the memory and the permission to correct. Holding the filter fixed, planning for one correction helps by 2.63 points. The corrected GRU fits scored 61.47%, 62.01% and 61.94% for seeds 17, 29 and 43 respectively.

## What the filter learns

The [prespecified control](compact_protocol.md) estimates two ternary turning responses, one per orientation. It uses the measured terminal rotations from all 16 training deliveries. This is extra continuous training supervision compared with the binary success labels used by the GRU. Neither the written records nor the training targets include the insert location or friction. A two-axis response estimate is a domain-specific competitor.

Training-only quantile boundaries were −3.95° and +4.06°. The finite filter combines a prior over response pairs with the likelihood of each incoming command and yaw bin. After every update it snaps to one of eight representative points. Four-fold training-only validation chose a 5% prior mixture, exponent 1 and a merge between (0, +1) and (+1, +1). Mean squared response error was 0.0494 on the held-out training folds. No evaluation scores entered this choice.

The resulting writer needs a single table lookup per observation. The table and query likelihood ratios occupy 16,768 shared bytes. The query also uses a shared kernel reference bank of 1,728 training profiles. Only a three-byte word persists per episode. An actual request needs one initial-direction score table and one continuation score table. Across the 8,640 requests in the local case bank, shared evaluation used 1,728 prefix tables, 5,620 continuation tables, and 1,728 additional committed diagnostic tables. The filter fit took 0.57 seconds and evaluation with the paired controls took 1.61 seconds locally. Timings exclude Python startup.

## Verification and scope

- The packed implementation matched every one of 1,769,472 writes across 27,648 sampled interleavings. Since each station updates independently and the requested station is uniform, the scores average each of its 18 settings exactly. The 48 independent fixtures are the units for 20,000 paired bootstrap draws, seed 191223. The intervals condition on the fitted models. The comparisons are exploratory.
- The test suite replayed all 8,640 committed and corrected physical decisions by direct weighted summation, matched all frozen arrays in a training-only refit, checked packed bytes independently, and verified the paired headroom interval. Removing the code reproduced the archived no-memory decisions.
- The experiment recombines recorded MuJoCo outcomes. No new simulator rollouts, selection training or confirmation cases were used. This control alone cannot establish a ten-point improvement or rule it out for an unrestricted memory method.

## Reproduce

Run from the project root with the original build/fetch_turn training and development banks and the archived feedback results. The two fitting and evaluation commands create new files and refuse to overwrite existing evidence. The test command replays the existing results read-only.

```sh
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PY="$HOME/miniconda3/envs/pretrain/bin/python"
"$PY" scripts/aggregate_results/fetch_turn_compact.py fit
"$PY" scripts/aggregate_results/fetch_turn_compact.py evaluate
"$PY" -W error::RuntimeWarning -m unittest discover -s tests/pusht -p 'test_fetch_turn_compact.py' -v
```

[Filter source](../../scripts/aggregate_results/fetch_turn_compact.py) · [Checks](../../tests/pusht/test_fetch_turn_compact.py) · [Fit receipt](compact_fit.json) · [Frozen filter](compact_fit.npz) · [Commands, codes and paired statistics](compact_scores.json)
