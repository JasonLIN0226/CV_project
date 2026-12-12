# When should a PushT deletion earn feedback?

Per-step feedback lowered prediction error earlier in the trajectory and raised it at the final query on both PushT variants. At the final query, the three possible centers of gravity produce different futures from identical recent observations and actions. Earlier in the trajectory, the same historical cue can make the frozen reader's forecast worse. The selector learns this conflict.

## Matched comparison

Each training arm used the same released reader, causal selector, two archive slots, four recent frames, optimization budget and greedy deployment. Final-only training scored each candidate deletion on the final forecast. Per-step training assigned half the weight to the final forecast and split the other half evenly across earlier eligible forecasts. Each forecast error is the mean standardized visual-feature MSE at +6 and +12. The main comparison uses the original fixed-survivor continuation. [Protocol](protocol.md)

| Validation set | Training | Earlier MSE ↓ | Final MSE ↓ | Kept a cue | Identified correct sibling |
|---|---|---:|---:|---:|---:|
| With distractor | Final only | 1.137 | 0.380 | 99.7% | 79.7% |
| With distractor | Per step | 1.052 | 0.429 | 82.6% | 66.8% |
| Clean | Final only | 0.920 | 0.417 | 100.0% | 79.5% |
| Clean | Per step | 0.762 | 0.532 | 52.8% | 53.0% |

The paired increase in final MSE was **0.049** with a distractor (95% interval 0.031 to 0.067) and **0.115** on clean PushT (0.085 to 0.146). Earlier MSE fell by 0.084 (0.067 to 0.103) and 0.158 (0.116 to 0.200), respectively. On the per-step objective itself, the changes were −0.018 (−0.026 to −0.010) and −0.022 (−0.043 to +0.0001). Thus the terminal loss alone would conceal the improvement the per-step signal was designed to reward. [All metrics and paired intervals](summary.json)

## Where the final performance went

| Diagnostic at the final query | With distractor | Clean |
|---|---:|---:|
| Recent frames and actions only, MSE | 0.569 | 0.621 |
| Two annotated cue frames, MSE | 0.392 | 0.414 |
| Cue from a different center of gravity at the same times, MSE | 1.047 | 1.121 |
| Best pair chosen with hindsight, MSE | 0.309 | 0.355 |

- **Does the task need history?** In all 32 validation families per variant, the three siblings have exactly the same four recent-frame features and actions at the final query. Their observed futures differ at both horizons. The recent-only reader identifies the correct sibling 33.3% of the time.
- **Can the reader use the cue?** Supplying the correct marker substantially improves the final forecast. Swapping just the archived cue for a sibling's cue at the same timestamps more than doubles final MSE. Cue content matters, and the hindsight best pair shows that other retained evidence can also be useful.
- **What happens earlier?** In 3,243 earlier +12 episode-clocks per variant with identical sibling recent inputs, actions **and future**, adding the correct marker raised MSE from 1.317 to 1.567 with a distractor and from 1.160 to 1.465 on clean PushT. At the final +12 query the same intervention reduced MSE from 0.743 to 0.474 and 0.810 to 0.499. The reader was originally trained at the designated query with cue-selected memories.
- **Does the selector retain it?** On clean PushT, among the 136 seed–episode cases where only final-only training kept a cue, per-step final MSE was 0.249 higher. Among the 152 cases where both kept one, it was 0.005 lower. These groups describe learned behavior. The cue-swap intervention above separately tests the reader.

## Two follow-ups

**Credit under the selector’s own later deletions.** We priced both targets by exact dynamic programming under the same released stochastic selector and trained each with one policy-improvement step. Per-step feedback still raised final MSE, from 0.383 to 0.545 with the distractor and from 0.416 to 0.595 on clean PushT. The paired increases were 0.162 (0.129 to 0.197) and 0.180 (0.149 to 0.211). Changing who makes later deletions did not resolve the conflict in the reader's scores.

**Let the reader ignore history.** A gate fitted solely on training families enabled the history reader at 8 of 100 earlier clock-and-horizon cells for every seed. The other cells used the recent-only forecast. We kept the original reader at the final query and retrained the per-step selector. It retained a cue in 100% of episodes and reached final MSE **0.384 with a distractor and 0.417 on clean PushT**. Differences from final-only training were +0.005 (−0.005 to +0.016) and −0.0005 (−0.0036 to +0.0025). With the same calibrated reader at evaluation, both the original final-only and gated selectors had earlier MSE 0.999 with a distractor and 0.752 on clean PushT. Most of the earlier improvement came from changing the reader. The gate uses absolute episode time and this follow-up was motivated by validation results. Transfer to unseen timing requires a new test. [Gate and sibling comparisons](../../scripts/train_scorer/pusht_clock_gate.py)

## Sampling, compute and reproduction

Each corpus used 960 training families (2,880 episodes) and 32 validation families (96 episodes), with seeds 17, 29 and 43. Both main arms for a given seed ran on the same Torch compute node with the same CPU software and thread count. Intervals are percentile intervals from 20,000 paired family bootstraps after averaging siblings and fixed seeds. Seeds, siblings and clocks are repeated measurements. The two corpora share the same design.

The two targets share one frozen forecast cache. All clocks require 60,455,316 candidate pair forecasts per corpus and seed. Terminal clocks alone require 3,541,392, about 17 times fewer. These are distinct two-horizon forecasts, batched in practice. Deployed selectors use the same predictor-call budget. The archived selectors reproduced every original validation memory with a maximum final MSE difference of 0.00000224. The executable checks also compare exact future credit with explicit sequence enumeration on small cases. [Torch launcher](../../torch/pusht_feedback.sbatch) · [Training and evaluation](../../scripts/train_scorer/pusht_feedback.py) · [Verification tests](../../tests/pusht/test_stream_feedback.py)
