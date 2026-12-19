# Memory RL beyond exhaustive dynamic programming

**Use sampled policy gradients for training and exact DP as a small-problem reference.** We can now train a two-slot policy on PushT using forecasts only for visited memories. A separate sampler supports arbitrary slot counts. At deployment the learned policy handled 192 extra decisions in the same simulator. It still matters how the policy starts and which observations it retains together.

[Mathematical objective](method.md) · [Study protocol](protocol.md) · [Reproduction](reproduction.md) · [Training code](../../scripts/train_scorer/acquisition_sparse.py) · [General sampler](../../src/bounded_memory/methods/sampled_risk.py)

![Training cue survival and long-delay paired forecast differences](summary.png)

**The strongest evidence for sampling concerns interference.** With 192 additional decisions and fresh distractors, the 16-path policy trained from scratch kept the transient cue in 93.1% of cases, versus 79.5% for exact DP from the same weights. Its final forecast error was lower by 0.02153 [0.00560, 0.03911]. A supervised start reduced the performance gap and improved absolute forecast quality. The strongest full-prefix imitation controls remain competitive. This study supports a scalable implementation and a specific robustness result on development data.

[All training costs and scores](scores.md) · [Long-delay learned baselines](baselines.md) · [Effect of visual interference](interactions.md) · [Which slots mattered](slots.md)

## What changed

At an overflow, the selector samples one of three deletions from its current probabilities. The frozen world model forecasts from the two surviving observations and the four most recent ones. Training uses the errors against the actual +6 and +12 image features. A deletion receives every weighted forecast error from that decision onward. We subtract the average remaining cost of the other independently sampled paths of that episode. The full mixed objective assigns half the weight to the final query and averages the other half over earlier queries. Deployment is greedy.

These are **on-policy memory decisions over offline physical records**. The selector sees projected visual observations, ages and causal action features. Only the world model receives the recorded action plan. Neither the marker labels nor a full-prefix imitation target participate in the sampled RL objective. The existing A6 world model was already trained to use full histories. Only random-start fits demonstrate end-to-end selector training without dense initialization.

## Main test on H200

[Six primary fits and paired intervals](scores_mixed16.md) · [Forecast replay](replay_mixed16.md)

Both sampled implementations used 16 paths and the same mixed-supervised start, world model, input histories, minibatch order, update count and greedy rule. The older implementation constructed all pairs once and reused them. Each entry is mixed MSE on development histories, lower is better. Brackets give 95% paired family intervals.

| Rendering | Visited only | Table sampling | Exact DP | Visited − table | Visited − exact |
|---|---:|---:|---:|---:|---:|
| Clean | 0.63495 | 0.63650 | 0.63693 | −0.00155 [−0.00717, +0.00378] | −0.00198 [−0.00723, +0.00340] |
| Distractors | 0.66033 | 0.65487 | 0.65389 | +0.00546 [−0.00105, +0.01196] | +0.00644 [−0.00233, +0.01586] |

The data leave the differences unresolved. No equivalence margin was set. Against continued supervision from the same start, sparse RL reduced mixed error on clean histories by 0.02512 [0.01474, 0.03667]. The improvement came mainly from earlier forecasts. With distractors the difference was +0.00301 [−0.00327, +0.00952]. The clean result alone cannot support superiority over learned controls.

**What scales.** During 30 epochs, clean and distractor continuations respectively evaluated 14.59M and 13.75M history-dependent forecasts after sharing identical requests within each batch. That is 24.1% and 22.8% of one reusable 60.46M-entry table. Only the continued RL stage receives this saving. The original supervised weights still used dense preprocessing. The [sparse initialization check](labels.md) reproduced the requested supervision labels on eight training histories per rendering, leaving a full sparse supervised fit untested.

**What still costs time.** Each sparse fit recomputed 4.15M recent-context forecasts, compared with 138,393 for the reusable table. The table implementation also shares token encodings and uses GPU graphs. Sparse training averaged 83.5 and 84.4 seconds. Table construction plus sampled training averaged 92.7 and 93.8 seconds. Table construction plus exact DP took about 85 seconds in both settings. This is a large reduction in enumerated work with little time advantage over exact DP on short histories. Input loading, supervised initialization, world model training and validation are excluded.

Before sharing repeated requests, the 16-path fit makes 66.43M logical visits over 30 epochs, more than one dense table at this length. Repetition within a batch is therefore important here. Training from random weights used only 6.11–6.22M history-dependent evaluations (10.1–10.3% of the table), in part because many paths converged to the same slots. A low call count alone cannot establish good exploration. Four paths from supervision used 15.3–15.4% and peaked at 775 MiB of PyTorch GPU allocations versus roughly 1,780 MiB with 16 paths. The four-path and 16-path policies had different sampling budgets.

## What makes long retention possible?

1. **A good start helps.** [Equal four-path CPU continuations](paired_cpu.md) initialized from supervision reduced mixed MSE relative to random starts by 0.04055 [0.02965, 0.05112] on clean histories and 0.01478 [0.00460, 0.02533] with distractors. The warm starts require extra work before RL. [From scratch](scores_cold4.md), four-path training used just 8.5–9.4% as many history-dependent evaluations as one complete table. Those contrasts with DP also change hardware and sampling budget.
2. **The initial probability can be misleading.** The [initial snapshot](exposure.md) gave a per-path final cue probability around 0.000025%, about one in four million. The [actual training replay](learning.md) found zero hits in the first 69,120 paths across six distractor fits. First hits occurred at optimizer steps 51–123. By epoch five the cue survived to the final query in 96.4% of sampled mixed paths and 98.7% of terminal-only paths. Shared parameters can change how earlier items are treated before any final success. These traces establish timing and leave the responsible gradient components open.
3. **Intermediate feedback was optional in this test.** The [terminal control](terminal.md) retained the full cost-to-go recursion, giving the last forecast weight one. Both policies used four paths and the same random numbers at each update, with different realized actions once weights diverged. All six fits used the same number of logical queries per policy. No interval for terminal-versus-mixed final MSE excluded zero. In the changing-distractor test the difference was −0.00822 [−0.01779, +0.00135].

## What changes after 192 extra decisions?

All selectors trained on 45–51 decisions. We replayed the original robot pushes with 64 or 192 additional neutral commands before the approach. The [stationary replay](hold_replay.md) reproduced the last four images, action suffix and every future frame exactly. Continuous coordinates had tiny residual differences. The [interference replay](changes_replay.md) then changed every inserted image while preserving the extended physical trajectory, actions and contact impulses. The longest streams have 237–243 memory decisions. Final-query MSE avoids averaging in a large number of stationary forecasts.

### Compare policies on identical physical histories

The [complete panel](baselines.md) evaluates 25 policies per fit. The [paired delay test](changes.md) includes these results with changing distractors. The start denotes the selector's initialization. Each learned row below uses the original H200 training environment except for the PaFu-KV adaptations, whose salience heads ran on CPU. Deployment uses CPU for every method.

| Policy | Start | Final MSE | Retained a marker |
|---|---|---:|---:|
| Recent only | — | 0.56149 | — |
| Exact DP, mixed | Random | 0.52351 | 79.5% |
| Sparse RL, 16 paths | Random | 0.50197 | 93.1% |
| Full-prefix imitation, mixed | Random | 0.51425 | 80.6% |
| PaFu-KV write-once adaptation | Attention supervision | 0.50292 | 99.7% |
| PaFu-KV rescore adaptation | Attention supervision | 0.50575 | 96.9% |
| Continued supervision | Mixed supervised | 0.49514 | 71.5% |
| Exact DP, mixed | Mixed supervised | 0.48044 | 95.5% |
| Sparse RL, 16 paths | Mixed supervised | 0.48777 | 97.2% |
| Sparse RL, 4 paths | Mixed supervised | 0.47726 | 95.5% |
| Full-prefix imitation, mixed | Mixed supervised | 0.47886 | 98.3% |
| Full-prefix imitation, terminal | Terminal supervised | 0.47212 | 97.2% |

The imitation arm uses the L2M-style full-prefix forecast objective in the same selector. It omits the original method’s auxiliary feature losses. The PaFu-KV adaptations have different policy inputs, scoring networks and training budgets. Additional starts and objectives appear in the full panel. H200 four-path RL scored 0.00160 below same-start imitation [−0.01625, +0.01322]. The primary 16-path result was 0.00891 above it [−0.00962, +0.02831]. Neither difference is conclusive. The lowest point estimate here belongs to the imitation control with terminal supervision and a different starting policy.

**What changed with new images?** At a fixed delay of 192 steps, replacing a static background with changing distractors reduced random-start exact DP retention from 91.7% to 79.5%. Random-start sparse RL stayed at 93.1%. The [paired change in the gap](interactions.md) was +12.2 points [6.6, 18.4] for retention and −0.01487 [−0.02580, −0.00395] for final error. For supervised starts the corresponding changes were +1.0 points [−0.7, 3.5] and −0.00168 [−0.00884, +0.00548]. The direct difference across starts excludes zero for retention but includes zero for MSE. This post hoc comparison isolates visual interference at fixed physical delay. It cannot attribute the effect to a particular optimization mechanism.

### Why keeping the cue is insufficient

The [four-path CPU diagnostic](baselines_paired.md) found an instructive counterexample to using cue retention alone. On 192 changing steps, PaFu-KV write-once retained the marked event 99.7% of the time, compared with 97.2% for supervised-start sparse RL. Its final error was higher, 0.50292 versus 0.47801. The two algorithms differ in inputs, capacity and training cost. The same-start full-prefix imitation control scored 0.47886, with a paired difference of −0.00085 [−0.01671, +0.01574] for sparse RL.

- [Slot intervention](slots_paired.md). Write-once stored two marked frames in 90.6% of cases, compared with 4.9% for sparse RL. For those PaFu pairs, keeping a random one of the two marked frames and replacing the other with the latest eligible frame lowered MSE by 0.01437 [0.00279, 0.02607]. This diagnostic uses unavailable marker labels.
- [Causal control](recency_paired.md). Automatically reserving a recent slot removed all double-marker pairs but barely moved mean error. [Paired reconstruction](recency_gap.md) shows why. In all 261 write-once double-marker cases the causal rule kept one of the same two marked frames, yet its chosen frame scored 0.01511 worse [0.00204, 0.02854] than the average over the two possibilities. Frame identity matters even when the marker and second slot are held constant.

The [full slot table](slots.md) and [recency check](recency.md) also include the primary 16-path policy. In the changing condition, it used exactly one marked frame on 95.1% of runs. Full-prefix imitation did so on 98.3%. Both strategies often combine the marked event with another observation. This behavior is shared by strong controls.

## Scope and verification

- All 18 H200 training fits and 18 CPU training fits completed. The [independent replay](replay.md) checked 219,456 horizon losses on the 24 fits in the main table. [Paired CPU](paired_cpu.md) and [feedback](terminal.md) analyses separately replayed the 12 extra CPU fits. [Native deployment verification](hold.md) also checked archived greedy pairs before extending the horizons.

- The [gradient audit](audit.md) checks per-step credit and duplicate handling. The [eight-slot check](budget.md) evaluated 2,833 distinct rows in one pass on four real training histories, compared with over 21 billion possible rows. The [400-step computation test](stress.md) uses repeated tensors. Neither measures eight-slot or 400-step prediction quality.
- The [chunked implementation](replay_method.md) recomputes selector logits in short blocks while keeping returns across block boundaries. It reduces saved activations and still retains detached trajectory information proportional to length. The fitted policies used the original unchunked estimator.
- There are 32 development families, each with three siblings and three matched fitted seed pairs. The 20,000 paired bootstrap draws resample families after averaging within family. Intervals condition on fitted seeds. These are exploratory results without a multiplicity adjustment. No confirmation families were opened.
- The stationary wait tests delay and visual interference on the same pushes. No experiment here demonstrates training on arbitrarily long physical histories, online physical-policy learning, success on unseen tasks or better executed decisions. [Physical qualification](../roadmap_20261212/physical-qualification-20261214.md) remains separate.
