# What can calibration tell a robot that live feedback misses?

**The puck reveals nearby friction during the push. A record of earlier pushes reveals what lies ahead.** With the same tap and identical current observations, two correct calibration records gave 55.71% success against 41.84% when the donor track was independent of the actual track. That is **+13.87 points [11.15, 16.65]**. A simple rule retaining two medium-speed trials gained almost exactly as much. This is evidence that memory changes physical decisions. It fails the [E3 requirement](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) for a ten-point lead over simple alternatives.

![A matched tap on three surfaces and success when changing the calibration evidence](feedback.png)

The left panel shows a deliberately illustrative case. At reset 23301 with the negative insert offset and the 360 mm center target, no single continuation succeeds on all three surfaces. The reactive control chooses command 11 and lands at 404, 260 and 326 mm. The projected pair chooses commands 9, 15 and 12 and succeeds on all three. The figure selects the first centerline case where those conditions hold. The right panel covers all 48 resets.

## What was physically tested?

We modified Gymnasium Robotics FetchSlide-v4 with a mass insert and three friction zones. In a controlled intervention, three tracks share the first zone and differ only beyond 155 mm. Three internal load placements give nine physical siblings per reset. Earlier probes are eight 26-tick launches from a reseated fixture. Their commands exclude 0.30. Each observation records the command ID, a displacement octile and lateral drift sign in one byte. The two-record methods get two bytes in total. The clock is public. The fitted decoder chose axial octiles with no sign contribution.

A late delivery goal specifies one of 15 target positions. The robot first taps at 0.30 for seven ticks, observes three planar motion increments from the last four poses, then chooses one of 16 continuation commands. The total is 26 ticks with no exit and a 50 mm goal radius. All candidates were executed after restoring identical simulator state within each sibling. The full seven-tick traces are exactly identical across each set of three tracks for the same reset and load. No deployable policy observes hidden parameters, outcomes or the upcoming tap while writing.

The **causal pair** is an approximate reference. At each overflow it keeps the pair whose predicted actions preserve the highest average success under the three-record forecast. Its actual delivery uses the observed tap. The **middle** rule retains the two tested amplitudes closest to 0.65. The **belief** control continuously projects a distribution over training profiles into a shared codebook and stores one uint16 index. The shared empirical world model estimates each continuation’s success by weighting observed outcomes from 96 disjoint training resets. Its parameters were set by six-fold training validation. The reactive comparison uses the earlier fitted 31-neighbor controller. This is a task qualification study. No new RL or supervised selector was trained, and it uses instrument readings instead of raw images.

## Results on the same physical fixtures

Numbers are delivery success percentages. The original tracks also vary friction in the initial segment. The matched columns hold that segment fixed within reset. The replacement case uses independently assigned unmarked loads for each calibration shot, with all possible delivery loads equally likely afterward. All columns reuse the same 48 development families.

| Controller | Original tracks | Matched tracks | Matched, replacement loads |
|---|---:|---:|---:|
| Recent tap, shared model | 35.02 | 35.71 | 35.71 |
| Reactive nearest neighbors | 36.60 | 37.31 | 37.31 |
| All eight calibrations | 56.45 | 56.84 | 55.57 |
| Causal pair | 54.94 | 55.71 | 55.46 |
| Middle-speed pair | 54.74 | 55.93 | 54.94 |
| Streaming belief | 52.79 | 53.63 | 53.41 |
| FIFO | 52.61 | 52.82 | 51.88 |
| First two contacts | 49.92 | 52.41 | 51.53 |
| Random reservoir | 50.43 | 52.38 | 50.98 |
| First and last | 51.34 | 53.44 | 51.91 |
| Best pair chosen with outcomes, shared over possible goals and future loads | 66.33 | 67.58 | 64.04 |

- **F1.** Holding the reset and load fixed, the best common continuation scores 61.06%. Choosing separately for each downstream surface scores 73.56%. The gain is 12.50 points [10.42, 14.61]. In 35.14% of matched goal groups, no common optimal action exists, allowing ties. This is a finite, outcome-informed comparison with knowledge of the load group. It falls below the 15-point development target for that individual hidden factor. The 19.52-point improvement [16.42, 22.61] for full calibration over a fitted reactive controller is a separate comparison. It can include better estimation of load and initial friction, or a better decision rule.
- **E3.** On matched tracks the causal pair recovered 94.2% of the fitted full-history benefit. It saved 1,524 deliveries that reactive control missed while losing 332 it would have made. Its lead over the middle rule was −0.22 points [−1.98, 1.50]. On the original tracks it was +0.20 [−1.11, 1.48]. The middle rule is eligible because it uses visible command amplitudes. Further recurrent controls cannot undo this failure.
- **What the memory controls.** Each track served once as memory donor for each of the three actual tracks at fixed reset, load, goal, schedule and tap. Correct evidence versus a uniform independent donor added 13.87 points for the causal pair and 13.76 for middle. Their difference was +0.11 [−0.96, 1.18]. Forcing a different donor left the causal pair at only 34.90% and changed its command 65.57% of the time. The reactive controller remained at 37.31%. The loss from a bad donor can exceed the F1 contrast because the donor policy can perform worse than the best common action. [Swap design](swap.md) · [Measurements](swap.json)
- **E4.** With a fresh payload the frozen causal pair beat middle by +0.51 [−0.80, 1.86]. Live feedback added +1.78 [0.93, 2.65] to the pair, an increase of +1.02 [0.19, 1.87] from the fixed-load experiment. The tap was more helpful when the earlier load could differ. Correct memory still beat independent donors by 13.91 [11.14, 16.74]. These are compositions of complete, physically executed launches with reset between shots. [Design](transfer.md) · [Results](transfer.json)

## Where could a better policy still help?

With eight probes and a fixed load, choosing two indices for the whole reset using all outcomes can gain at most 6.02 points [4.88, 7.24] over middle. Permitting a different pair for each distinguishable history raises that optimistic gain to 11.62 points [10.14, 13.16]. At four probes, even the best state-specific choice has an 8.30-point margin [6.93, 9.77]. The feasible projected reference’s largest lead across two to eight probes was 1.94 points at five. [Prefix bounds](bounds.md) · [Data](bounds.json)

**The replacement task imposes a stricter constraint.** Even an outcome-aware choice of two records must keep one pair for all three possible future loads and all goals. For each calibration stream we enumerated all 28 pairs, computed each pair’s success averaged over these 45 possibilities, then took the maximum. The resulting 64.04% ceiling is only 9.09 points [7.82, 10.42] above middle, using unrounded rates. Allowing the choice to depend on the still unknown delivery load would inflate the ceiling by 3.37 points [2.78, 4.02].

An additional model averages each probe likelihood over the three loads on each training track. This uses paired training metadata. It reached 57.05% with full calibration, 56.04% with the projected pair, 55.26% with middle and 55.10% with the compact belief. Its shared ceiling led middle by 8.88 points [7.57, 10.28]. The paired bounds exclude a ten-point win **on these specific development tables with these fixed decoders**. Both intervals extend above ten. There is no population-level exclusion and no bound on a new world model.

## Verification

- [Controlled design](protocol.md) · [Estimator](estimator.md) · [Training-only validation](calibration.json) · [All decisions](scores.json) · [Reproduction and cost](reproduction.md)
- The [simulation bank](bank.json) includes 10,800 launches and repeats. [Live replay](live.json) added 3,888 launches. All 432 selected deliveries with eight re-executed probes matched the retained pair, command and physical trajectory exactly. These are deterministic fidelity checks.
- [Outcome audit](audit.json) independently recomputed 207,360 action labels, 220,320 selected outcomes and 45 intervals. The [replacement audit](transfer_audit.json) checked 622,080 selected outcomes and 1,088,640 pair outcomes across two models.
- Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 191223. They condition on fitted models, the realized calibration schedules and selected controls. Reused development data, multiple comparisons and follow-up analyses make all results exploratory. No independent confirmation data were opened.
