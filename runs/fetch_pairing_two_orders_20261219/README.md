# Two orders and a shrinking inventory

**Planning the deliveries helped more than extending the memory policy's lookahead.** With the same full evidence, the two-order planner changed 28.96% of first choices and gained 3.03 points [2.43, 3.66] over greedily filling the first order. Holding the planner fixed, a two-slot reference planning across the whole inspection stream led a two-event rule by only 0.40 points [0.02, 0.76]. This [training pilot](protocol.md) fails the roadmap's physical qualification criteria.

[Measurements](results.json) · [Evaluator](../../scripts/aggregate_results/fetch_pairing_two_orders.py) · [Independent value and action check](verify.py)

The robot inspects four near and four far pucks in modified FetchSlide. It must pick a pair for the first handoff before it knows the second order. Those pucks are consumed, reducing 16 choices to nine. The near and far pucks must reach their respective axial delivery windows at tick 26. The original [manufacturing bank](../fetch_pairing_20261214/grades.md) supplies all physical trajectories. The robot and delivery fixture reset between handoffs. The shared inventory provides the link between decisions. This is an instrumented allocation task, with no continuous physical trajectory connecting the launches.

## Observed performance

Success percentages use the same sampled assignments and both possible second requests. The mean gives both shipments equal weight. The last column requires success on both.

| Policy | First | Second | Mean | Both |
|---|---:|---:|---:|---:|
| Physical state with optimal allocation | 59.91 | 42.72 | 51.32 | 25.78 |
| Full observation history | 54.44 | 33.52 | 43.98 | 18.46 |
| Two records with full inspection planning | 41.16 | 16.11 | 28.64 | 1.86 |
| Two-event lookahead | 40.92 | 15.55 | 28.23 | 1.68 |
| One-event lookahead | 39.94 | 15.48 | 27.71 | 1.61 |
| Immediate evaluation | 35.94 | 14.79 | 25.37 | 1.54 |

The estimated common-action value was 6.72%. Because of uniformly permuted item addresses, even knowing the first pair's physical outcome cannot distinguish the remaining addresses without earlier measurements. Among the sampled inventories 81.79% had no universally optimal assignment under permutation.

| Development diagnostic | Result | Requirement |
|---|---:|---:|
| Physical information gain | 44.60 points [42.74, 46.72] | Substantial gain |
| Full history over common action | 37.26 points [35.40, 39.05] | At least 15 points |
| Causal recovery of this gain | 58.82% | At least 70% |
| Causal lead over best assessed simple control | 0.40 points [0.02, 0.76] | At least 10 points |

## Which bottleneck remained?

The two-record reference delivered the second shipment only 16.11% of the time, versus 33.52% for the full archive. Telling the reference the second request before inspection added only 0.37 points [−0.27, 0.95] in mean delivery success. The shared pair must serve up to four different pucks. Selecting whichever of all 28 possible retained pairs has the highest expected return under the frozen model, with retrospective access to the complete inspection history, reached 33.37%. Its ranking can still be wrong. Allowing the pair selector to see the actual delivery outcomes before choosing a common pair raised this to 42.16%. This privileged ceiling is 13.93 points [12.21, 15.97] above the best simple alternative. The gap leaves logical room for future improvement. It does not establish what a causal selector could achieve.

The causal reference uses backward induction under independent future sensor codes. Actual sampling is without replacement. Both shipments share the same frozen, task-specific success table. All controllers observe the depleted inventory for the second shipment. The table does not use the first landing to update its prediction for the remaining parts. The compact controls represent each of the eight parts with two bits. No recurrent or new selector training was needed to reject this task.

## Evidence and checks

The first 32 manufacturing fixtures supplied sensor centroids and physical outcome probabilities. The remaining 16 supplied pilot outcomes with 128 inventory assignments each. These fixtures informed earlier designs. Confidence intervals use 20,000 paired resamples of whole fixtures conditional on the fitted table. They are exploratory. This check used no development or confirmation banks and ran no fresh simulator launches.

The [verification](verify.py) reproduced the action values and retained-policy scores by enumerating all nine legal continuations of each initial pair on every sampled inventory. It also verified the outcome ceiling across all 28 possible two-record memories. Use Python 3.11 with NumPy 2.4.2 and scikit-learn 1.9.0, running the first command only when the result has not already been saved.

~~~sh
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/aggregate_results/fetch_pairing_two_orders.py
python runs/fetch_pairing_two_orders_20261219/verify.py
~~~
