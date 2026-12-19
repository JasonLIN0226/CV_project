# PushT with a frozen reader and two historical slots

[Full estimates and costs](all.json) · [SPACE paper](https://arxiv.org/html/2609.32592v1) · [Upstream controller](https://github.com/GilliaN-HJ/SPACE)

Development only. Each comparison uses the same frozen reader, episodes and +6 and +12 forecasts. SPACE uses a training-only retrieval bank. At every eviction it sees candidate forecasts conditioned on a supplied 12-step action plan. The DP selector lacks access to that plan at write time. The historical reader used cue supervision. No method receives cue labels at deployment.

The primary contrasts are B3 minus SPACE paper. B3 starts from the supervised B0 checkpoint. B1 starts randomly and B4 adds cooling to the warm start. DP uses the final greedy policy trained for the indicated metric. Mixed MSE gives equal weight to the terminal query and mean earlier error. SPACE is scored under both metrics with the same decisions.

SPACE paper uses reservoir continuation. SPACE code follows the released rollout code's uniform eviction among the three candidates. Both use 16 warmup decisions. The short variant uses two. These are adaptations to the PushT reader and MSE. All comparisons beyond the primary contrasts are secondary.

Reader seeds 17, 29, 43 and selector seeds 17, 29 and 43. Intervals are marginal 95% percentiles of 20,000 paired resamples of 32 physical families. They condition on fitted seeds and keep siblings together. Negative differences favor the first method.

| B3 minus SPACE paper | Terminal MSE difference | Mixed MSE difference |
|---|---:|---:|
| Clean | -0.18708 [-0.22974, -0.14360] | -0.06382 [-0.08554, -0.04255] |
| Distractors | -0.16698 [-0.21014, -0.12417] | -0.05914 [-0.07841, -0.03897] |

| Method | Clean terminal | Distractors terminal | Clean mixed | Distractors mixed |
|---|---:|---:|---:|---:|
| B0 | 0.41661 | 0.38299 | 0.64451 | 0.73692 |
| B1 | 0.41872 | 0.46465 | 0.68730 | 0.78429 |
| B3 | 0.41845 | 0.38559 | 0.64101 | 0.73167 |
| B4 | 0.41810 | 0.38488 | 0.64743 | 0.73407 |
| SPACE paper | 0.60553 | 0.55256 | 0.70483 | 0.79081 |
| SPACE code | 0.60589 | 0.55194 | 0.70547 | 0.79083 |
| SPACE short | 0.60117 | 0.55215 | 0.70518 | 0.79176 |
| Reservoir | 0.60117 | 0.55215 | 0.70518 | 0.79176 |

## Controller activity and cost

Counts and times sum over evaluated seeds and episodes. SPACE runs on CPU and DP training ran on GPU. Timings cover different operations and do not establish a speed comparison. The JSON records bank creation and shared DP table costs separately.

| Rendering | Controller | Decisions | Eligible | Overrides | Candidate calls | Seconds |
|---|---|---:|---:|---:|---:|---:|
| Clean | SPACE paper | 41,148 | 27,324 | 55 | 123,444 | 9.01 |
| Clean | SPACE code | 41,148 | 27,324 | 45 | 123,444 | 9.00 |
| Clean | SPACE short | 41,148 | 39,420 | 0 | 123,444 | 8.83 |
| Distractors | SPACE paper | 41,148 | 27,324 | 37 | 123,444 | 9.50 |
| Distractors | SPACE code | 41,148 | 27,324 | 29 | 123,444 | 9.10 |
| Distractors | SPACE short | 41,148 | 39,420 | 0 | 123,444 | 9.02 |

The bank size includes indexes and basis for one controller. Offline forecast counts and time cover both continuations together, once per reader and rendering, shared by three selector seeds.

| Rendering | Reader | Bank states | Bytes per controller bank | Offline calls | Offline seconds |
|---|---:|---:|---:|---:|---:|
| Clean | 17 | 5,760 | 47,363,584 | 155,673 | 5.51 |
| Clean | 29 | 5,760 | 47,363,584 | 155,673 | 5.18 |
| Clean | 43 | 5,760 | 47,363,584 | 155,673 | 5.04 |
| Distractors | 17 | 5,760 | 47,363,584 | 155,673 | 5.24 |
| Distractors | 29 | 5,760 | 47,363,584 | 155,673 | 5.12 |
| Distractors | 43 | 5,760 | 47,363,584 | 155,673 | 5.15 |
