# How much does the retention budget matter?

This [E4 development check](../../docs/context-retention-for-pretrained-world-models.md#e4-controlled-difficulty-variations) varies only the number of retained calibration records. It reuses the [local evidence study](local_evidence.md) and its original [FetchSlide load bank](load.md), including previously seen K = 2 results. No simulator changes, new data, learned selectors or confirmation runs.

## Matched conditions

Use the first eight probes, the axial octile and lateral sign sensor, the same training-only local evidence world model and its maximum predicted success planner. Each of 96 training and 48 development families crosses three tracks with three inserts. Each profile receives all 15 equally likely goals after the final write. One memory must serve all goals. Score the archived physical outcome of the chosen command from the common 16-action set. Use paired 95% percentile intervals with 20,000 whole-family draws at seed 191223.

K = 1, 2, 4, 8 permits exactly K raw one-byte probe records at the decision. Each record contains its speed tag. The shared trial index is known. No per-episode metadata or hidden recurrent state may persist between probes. The incoming probe and temporary scoring computations are discarded after each write. K = 8 retains everything. The empty history provides the recent-only comparison.

## Comparisons

* Repeat the first, FIFO, evenly spaced, random reservoir, fastest, medium-fast, central and high-octile rules. Even spacing rounds a linear grid including both ends, with the first record at K = 1. Reservoir draws use seed 191210. Rank individual observed commands by their average positive improvement over the best prior command for each goal. Stable ranks favor earlier records.
* At each overflow try deleting each of the K + 1 records, including the incoming one. Break ties by deleting the earliest. **Goal coverage** maximizes the average across goals of the largest individual improvement left. **Predicted value** maximizes mean predicted success under the resulting memory. **Projection** scores the commands chosen under each resulting memory using the forecast from the K + 1 pool. It is a feasible greedy causal reference. No rule sees the realized goal when writing.
* Enumerate all exact-size subsets. Under the same planner pick one subset for each physical profile that maximizes true success averaged across the 15 goals. This privileged ceiling uses outcomes and can retrieve forgotten probes. Also report an upper bound allowing any size up to K, including zero. A smaller subset may perform better with an imperfect world model.
* Reproduce the stored K = 2 actions, memories, per-family scores and privileged ceiling. Check the independent two-record reference implementation and all K = 8 identities. Report persistent bytes, calls and timing separately.

Compare projection with the strongest included rule, including individual and coverage scores. Report the remaining margin over the E3 70% recovery threshold, the lead over that rule and the privileged ceiling's lead over the rule. A lead below 10 points even for the exact-size ceiling precludes E3 for this exact-size model and planner. A feasible lead below 10 points with a larger ceiling leaves an unresolved gap. A preliminary pass still requires the full matched E3 control panel and independent validation. Development intervals do not adjust for method or budget selection.
