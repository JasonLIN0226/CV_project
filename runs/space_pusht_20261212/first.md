# PushT with a frozen reader and two historical slots

[Full estimates and costs](first.json) · [SPACE paper](https://arxiv.org/html/2609.32592v1) · [Upstream controller](https://github.com/GilliaN-HJ/SPACE)

Development only. Each comparison uses the same frozen reader, episodes and +6 and +12 forecasts. SPACE uses a training-only retrieval bank. At every eviction it sees candidate forecasts conditioned on a supplied 12-step action plan. The DP selector lacks access to that plan at write time. The historical reader used cue supervision. No method receives cue labels at deployment.

The primary contrasts are B3 minus SPACE paper. B3 starts from the supervised B0 checkpoint. B1 starts randomly and B4 adds cooling to the warm start. DP uses the final greedy policy trained for the indicated metric. Mixed MSE gives equal weight to the terminal query and mean earlier error. SPACE is scored under both metrics with the same decisions.

SPACE paper uses reservoir continuation. SPACE code follows the released rollout code's uniform eviction among the three candidates. Both use 16 warmup decisions. The short variant uses two. These are adaptations to the PushT reader and MSE. All comparisons beyond the primary contrasts are secondary.

Reader seeds 17 and selector seeds 17, 29 and 43. Intervals are marginal 95% percentiles of 20,000 paired resamples of 32 physical families. They condition on fitted seeds and keep siblings together. Negative differences favor the first method.

| B3 minus SPACE paper | Terminal MSE difference | Mixed MSE difference |
|---|---:|---:|
| Clean | -0.18550 [-0.22877, -0.13994] | -0.06378 [-0.08768, -0.04014] |
| Distractors | -0.16684 [-0.20874, -0.12376] | -0.05804 [-0.07796, -0.03743] |

| Method | Clean terminal | Distractors terminal | Clean mixed | Distractors mixed |
|---|---:|---:|---:|---:|
| B0 | 0.42064 | 0.38629 | 0.64136 | 0.73580 |
| B1 | 0.42035 | 0.50848 | 0.68814 | 0.78530 |
| B3 | 0.42304 | 0.38329 | 0.64165 | 0.73262 |
| B4 | 0.42347 | 0.38238 | 0.64746 | 0.73277 |
| SPACE paper | 0.60854 | 0.55013 | 0.70543 | 0.79066 |
| SPACE code | 0.60557 | 0.55103 | 0.70463 | 0.79118 |
| SPACE short | 0.60366 | 0.55199 | 0.70473 | 0.79197 |
| Reservoir | 0.60366 | 0.55199 | 0.70473 | 0.79197 |

## Controller activity and cost

Counts and times sum over evaluated seeds and episodes. SPACE runs on CPU and DP training ran on GPU. Timings cover different operations and do not establish a speed comparison. The JSON records bank creation and shared DP table costs separately.

| Rendering | Controller | Decisions | Eligible | Overrides | Candidate calls | Seconds |
|---|---|---:|---:|---:|---:|---:|
| Clean | SPACE paper | 13,716 | 9,108 | 23 | 41,148 | 3.02 |
| Clean | SPACE code | 13,716 | 9,108 | 14 | 41,148 | 3.03 |
| Clean | SPACE short | 13,716 | 13,140 | 0 | 41,148 | 2.95 |
| Distractors | SPACE paper | 13,716 | 9,108 | 9 | 41,148 | 3.18 |
| Distractors | SPACE code | 13,716 | 9,108 | 6 | 41,148 | 3.18 |
| Distractors | SPACE short | 13,716 | 13,140 | 0 | 41,148 | 3.13 |

The bank size includes indexes and basis for one controller. Offline forecast counts and time cover both continuations together, once per reader and rendering, shared by three selector seeds.

| Rendering | Reader | Bank states | Bytes per controller bank | Offline calls | Offline seconds |
|---|---:|---:|---:|---:|---:|
| Clean | 17 | 5,760 | 47,363,584 | 155,673 | 5.51 |
| Distractors | 17 | 5,760 | 47,363,584 | 155,673 | 5.24 |
