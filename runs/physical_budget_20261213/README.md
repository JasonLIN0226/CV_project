# How much memory does the two-station PushT task require?

**With 32 bytes a simple running estimate already captures 65.90% success.** On these same development cases, a perfect choice among the 16 pushes reaches 74.79%. At budgets of 48, 96 or 192 bytes, a new selector therefore cannot achieve the required ten-point advantage over this baseline on the fixed action table. At 24 bytes the first screen left 11.22 points. A follow-up lowered this gap to 9.31 points by learning which response statistics to keep from the training data. All four budgets now fail the ten-point criterion on this development table.

[Prespecified controls](protocol.md) · [All 33 configurations, per-seed values and paired intervals](budget_26503455.json) · [Torch checks](job-26503455.log) · [Code](../../scripts/evaluate/physical_budget.py)

## One fitted outcome prediction per decision

The two simulated objects are explored in order. Only after exploration does the agent learn the requested object and rotation. Every policy receives the same recent observations and commands for that object. Each raw historical record consumes 24 bytes, including its timestamp. The running estimates store a quantized summary of how each object responded during exploration. They use knowledge of the geometry and commanded actions. The policies learn the outcomes of candidate pushes. Their storage rules are fixed.

| Total budget | Record slots | Temporal coverage | Best initial summary | Gap to factual ceiling, points [95%] |
|---|---:|---:|---:|---:|
| 24 bytes | 1 | 48.09% for A, 45.94% for B | 63.58% | 11.22 [8.47, 14.10] |
| 48 bytes | 2 | 60.83% | 65.90% | 8.89 [6.77, 11.15] |
| 96 bytes | 4 | 62.29% | 65.90% | 8.89 [6.77, 11.15] |
| 192 bytes | 8 | 62.64% | 65.90% | 8.89 [6.77, 11.15] |

The one-record policies preassign that slot to a station. A request for the other station falls back to recent-only prediction. Larger coverage policies split records equally. A 24-byte summary can instead retain information about both objects, with 12 bytes each. The best initially tested encoding uses four bits on the first eight statistics and eight bits on the other eight. At larger caps, 16 one-byte statistics per station fit without spending the entire allowance. The previous action lookup, which needs one extra model evaluation during exploration per station, is excluded from this comparison.

Recent observations achieved 33.19% success and full-history features achieved 67.33%. At 24 bytes, exceeding the strongest measured simple policy by ten points requires at least 73.58%. It would require beating even the fitted full-history policy. This evidence establishes neither a viable selector nor qualification. The factual ceiling is an upper bound for open-loop action choice on this sample only. The [original matched feedback test](../physical_qualification_20261212/README.md#two-station-late-target-pilot) found just 6.94 points of history benefit once corrective feedback was allowed.

These are 16 reused pairs of development families with three fixed seeds. Each confidence interval comes from 20,000 paired bootstrap resamples of the independent pairs. The intervals are descriptive and do not adjust for choosing the highest-scoring baseline. All archived comparisons and the original F1 checks reproduced in CPU job 26503455.

## What changed at 24 bytes?

A [separate exploratory follow-up](precision_protocol.md) held the tasks, seeds, recent context, tree architecture, persistent memory and one-call limit fixed. The active input to each writer includes both observed poses in the current transition and the command between them. With only isolated poses this budget calculation would need to charge for saving the previous pose.

| Quantized response per station | Success | Best possible gain, points [95%] |
|---|---:|---:|
| Eight four-bit and eight eight-bit values, initial best | 63.58% | 11.22 [8.47, 14.10] |
| Sixteen six-bit values | 64.20% | 10.59 [8.72, 12.50] |
| Twelve eight-bit values chosen on training families | 65.49% | 9.31 [7.08, 11.56] |

A training-only outcome predictor ranked the statistics. The twelve selected coordinates are shared across episodes. Each write updates just those 12 bytes at the current station. This is supervised, task-specific feature selection. It has no learned online eviction policy. It improved success by 1.91 points [0.17, 3.89] over the previous 24-byte leader. The difference from the six-bit version was 1.28 points [−0.62, 3.23]. Both use the same 16 development pairs, with unadjusted intervals. The ceiling interval includes ten points, so the population margin remains unresolved.

[Seven validation tests](precision-26503778.log) · [Comparisons and coding constants](precision_26503778.json) · [Implementation](../../scripts/evaluate/physical_budget_precision.py)

## Why storing one station can lose even with perfect action choice

When the user requests either station with equal probability after storage, keeping one station’s history leaves the other with only its recent context. In this comparison the unserved station must use the archived recent-only action. We grant a hypothetical evaluator knowledge of all outcomes to decide which one to serve, and perfect push selection at that station. It still has to pick one station before the request or angle is known.

Let $C_s$ be the factual best success at station $s$, averaged over the five goals, and $R_s$ the success of the archived recent-only actions for those goals. For each sibling pair and fitted seed the upper bound is

$$
U = \frac{1}{2}\max\{C_A+R_B, R_A+C_B\}
= \frac{1}{2}\big[C_A+C_B-\min\{C_A-R_A,C_B-R_B\}\big].
$$

The maximum comes after averaging over goals. Computing a different address for each request would give the writer information the task withholds. The bound grants the address for free. Real adaptive storage would have to encode it.

| Policy or upper bound | Success [95%] | Difference from adaptive upper bound, points [95%] |
|---|---:|---:|
| Only A, perfect choice there | 55.17% [53.30, 57.15] | |
| Only B, perfect choice there | 52.81% [50.76, 54.83] | |
| Adaptive choice of one station, perfect choice there | 61.76% [60.57, 62.88] | |
| Both stations, 16 six-bit statistics each | 64.20% [62.19, 66.18] | +2.44 [0.52, 4.29] |
| Both stations, 12 selected one-byte statistics each | 65.49% [63.26, 67.92] | +3.73 [1.51, 5.97] |

The trained summary exceeded this bound on 12 of the 16 development pairs. Distributing information across the two objects can help under a delayed request. This bound applies specifically to one addressed record with the fixed recent-only fallback. It leaves open other decoders, policies using the allocation as a signal, cross-object codes, alternative action menus and feedback controllers. It supplies no evidence that an RL-trained selector outperforms a learned competitor. The contrasts are exploratory.

[Proof and assumptions](bound_protocol.md) · [Bound on 36 sibling combinations per family pair](bound_26503979.json) · [Paired comparisons and per-family rates](paired_26504055.json) · [Replay code](../../scripts/evaluate/physical_budget_paired.py)
