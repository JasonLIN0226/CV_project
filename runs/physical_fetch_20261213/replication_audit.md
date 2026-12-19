# Independent check of 48 additional FetchSlide setups

**The 80-probe gap was 4.44 percentage points [3.24, 5.74].** Even the best realized joint launch per goal fell short of a ten-point advantage over the 146-byte estimate on this development sample. We independently reproduced 91 summaries and paired intervals from the reported decisions, including the noisy variants, with 20,000 whole-reset bootstrap draws. This check validates scores without refitting the policies.

[Design](replicate.md) · [Audit plan](replication_audit_plan.md) · [Physical checks](replication_audit_physical.json) · [Score checks](replication_audit_scores.json)

- Seeds 26100–26147 are disjoint from the original 144 setups. Every long probe used a different amplitude from the 16 deployment actions. The new schedules and crossed profiles matched their generators.
- All 48 sampled joint trajectories and 48 sampled long probes replayed exactly in an independently constructed MuJoCo model. All 39 sampled joint impacts involved positive normal impulse after the robot touched the near puck.
- We recomputed every one of the 34,560 goal labels. Of 6,912 launches, 5,753 had puck contact. No joint branch violated the table limits or showed direct robot contact with the far puck. All 8,035 successes involved an impact.
- Four of 2,304 original calibration trials crossed the workspace limit at speed ID 14. Two of 11,520 long probes crossed the forward center limit, both at amplitude 0.94. Extra replays of these two cases found 0.021 mm excess at probe 22 of reset 26132 and 1.326 mm at probe 52 of reset 26102. Neither dropped below the height threshold. All cases remain in the analysis.

| Prefix | Setups missing one puck out of 48 | Long probe exits | Streams with an exit out of 432 |
|---:|---:|---:|---:|
| 5 | 5 | 0 | 0 |
| 10 | 0 | 0 | 0 |
| 20 | 0 | 0 | 0 |
| 40 | 0 | 1 | 3 |
| 80 | 0 | 2 | 6 |

The long bank stores longitudinal displacements. Full-bank checks use recorded violation flags and independently reconstructed longitudinal positions. Full 3D checks apply to replays. Run the [script](../../scripts/aggregate_results/physical_fetch_replication_audit.py) from the repository root using the same local environment as the [earlier audit](length_audit.md), once without arguments for physical checks and once with `--scores` for paired statistics.
