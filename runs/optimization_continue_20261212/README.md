# PushT · Does switching to RL help?

[Training and pairing protocol](protocol.md) · [Household comparison with matched updates](../room_supervised_continue_20261212/README.md)

Start from identical supervised B0 weights within each comparison and keep the history-capable forecast model frozen. Evaluate continued cross-entropy (B0_more), exact expected risk under the current deletion policy (B3), and annealed exact risk (B4). Score greedy deployment after equal additional selector linear multiply–accumulates. Score each memory against the observed future at +6 and +12. The test measures prediction error. It does not measure control success.

## Final-query feedback

Clean trajectories · [Reader 17](first_terminal_v5b.md) · [Readers 17 and 29](interim_terminal_v5b.md)

Across the first two frozen readers and three selector seeds, greedy final MSE was 0.41878 for the starting selector, 0.41980 after continued supervision and 0.41971 after exact DP. Neither continuation clearly improved B0. All three kept the cue on every greedy trajectory. Their distributions over alternative deletion sequences differ sharply. At temperature 1 the expected MSE is 0.59206 for continued supervision and 0.41923 for DP. At temperature 0.3, the paired gap includes zero. A gain under sampling cannot establish a gain for the greedy selector.

On [distractor sequences with five verified seed pairs](interim_both_omit.md), greedy final MSE was 0.38460 at B0, 0.38282 after continued supervision and 0.38623 after DP. DP minus continued supervision was +0.00342 [−0.00306, +0.01087]. The [fully paired reader-17 result](first_both.md) also gives no clear final-query advantage. The missing historical pair is described below.

## Mixed feedback on both renderings

[Readers 17 and 29](interim_dense.md) · Three selectors per reader, 32 paired development families.

| Rendering | Starting B0 | Continued CE | Exact DP | Annealed DP | Exact DP − continued CE [95%] |
|---|---:|---:|---:|---:|---:|
| Clean | 0.51085 | 0.51697 | 0.50267 | 0.48616 | −0.01430 [−0.02643, −0.00213] |
| Distractors | 0.42708 | 0.43563 | 0.40786 | 0.40236 | −0.02777 [−0.04094, −0.01576] |

These are greedy final-query errors. With mixed training, there is room to improve cue retention. Exact DP retained the cue 5.21 points more often on clean sequences and 8.33 points more often with distractors than continued CE. The early loss increased. The change in the equally weighted early and final error was −0.00466 [−0.01058, +0.00087] for clean sequences and −0.00831 [−0.01264, −0.00390] for distractors. On clean sequences, annealing bought a larger final improvement at the cost of higher early error. Each feedback schedule has its own starting B0. Compare training rules within a schedule.

## Coverage and provenance

Use separate results for the first reader, the first two readers, and the three-reader grid. Reader seeds and selector seeds are 17, 29 and 43. Each rendering uses 32 development families. The historical terminal grid for distractors is missing reader 29 with selector 17. Its exact replay failed even on the source host. Preserve both arms of this historical pair outside the analysis. The original data and weights remain unchanged.

| Output | Interpretation |
|---|---|
| [First reader](first_both.md) | Reader 17, all three selectors, both renderings and feedback schedules |
| [Two readers](interim_both_omit.md) | First two readers, excluding the one missing pair from all terminal distractor arms |
| `cross_both_omit.md` | Three readers, with the same exclusion |
| `interim_both_rebuilt.md` and `cross_both_rebuilt.md` | Separate sensitivity analysis that refits all arms for the missing pair from one shared new B0 |

A report is generated only after every required paired score is available. For the original grid, the remaining L40S fits are legacy jobs 26368989 (14, 15, 17) and 26373658 (16), with a short public-queue job 26422245 for just B3 and B4. The original launcher skips completed cells. Checkpoints are checked in jobs 26423326 or 26423327 before CPU scoring 26423328 and report 26423329. The sensitivity run has isolated storage. Jobs 26423231, 26423232 and 26423233 fit and score the rebuilt pair, followed by reports 26423290 and 26423330.
