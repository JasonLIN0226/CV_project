# The goal helps a simple rule more than the adaptive writer

**Knowing the target before exploration reduced the two-record reference's lead by 4.00 percentage points [2.64, 5.35].** For a late request, the robot has to keep probes useful across 15 possible placements. When only one placement matters, it can rank each incoming trial by how likely the best launch suggested by that trial is to work.

[Fixed design](goal_time.md) · [Actions and paired intervals](goal_time.json) · [Replay](goal_time_checks.json) · [Original physical task](load_results.md)

| Bytes | Goal revealed | Projection | Tie sensitivity | Best measured simple rule | Projection lead in points [95%] |
|---:|---|---:|---:|---:|---:|
| 1 | After 8 | 56.05% | 56.05% | 52.78% | +3.27 [1.93, 4.66] |
| 1 | After 4 | 61.96% | 62.47% | 61.81% | +0.15 [−0.99, 1.31] |
| 1 | Before exploration | 63.06% | 63.87% | 63.94% | −0.88 [−2.08, 0.29] |
| 2 | After 8 | 65.49% | 65.49% | 62.04% | +3.46 [2.19, 4.75] |
| 2 | After 4 | 65.96% | 66.82% | 65.76% | +0.20 [−0.77, 1.14] |
| 2 | Before exploration | 66.02% | 67.04% | 66.56% | −0.54 [−1.56, 0.42] |

The two-record projection gained 0.52 points [−0.39, 1.45] from early disclosure. The strongest measured simple rule gained 4.52 [3.47, 5.59]. That control changed from coverage across goals to individual predicted success for the specified request. With one record, projection gained 7.01 points [5.56, 8.52] while individual success gained 11.16 [9.61, 12.73]. Each comparison uses exactly the same sensor and frozen forecast. The tie sensitivity uses average success across all requests to resolve ties on a known target. At most it led the best simple control by 3.46 points. None of these tested policies cleared ten.

The prior scored 26.31% and the model using all eight trials scored 67.84%. Each requested placement is an external input once disclosed. The shared memory logged in the prefix field is the buffer before the first goal-dependent eviction, including the mandatory first one or two tokens even with an early request. For a late request all eight writes are shared. A ranked rule needs one final model evaluation plus table lookups. Projection uses 22 evaluations at one byte and 25 at two. The comparison holds bytes and physical actions fixed while reporting the different inference costs.

The two-byte ceiling that can retrieve records and inspect actual outcomes still leads the best simple control by 11.88 points with late disclosure and 10.85 with early disclosure. This screen rules out the measured reference for E3. A stronger causal algorithm remains an open question for the loaded puck. The [paired analysis](goal_time.json) uses the same 48 development fixtures, with 20,000 bootstrap draws grouping all siblings and requests. Intervals are conditional on the trained model and selected comparator. No fresh physical trials or learned selectors were needed.

The [replay](goal_time_checks.json) checked 311,040 actions, 575,424 overflow decisions and 168 intervals. Changing future observations never changed an earlier write in 49,920 comparisons. One implementation detail differed from the plan. Tied ranks favor the first current slot, which can differ from acquisition order after a goal is announced halfway. Enforcing acquisition order instead removed seven successes out of 6,480 for the two-slot command ranking at halfway. It left the winning control and primary comparison unchanged.
