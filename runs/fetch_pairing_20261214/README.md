# FetchPairing qualification

**History improved physical decisions, but every variant missed the required ten-point lead over a simple controller.** The [F2 training plan](learned_plan.md) remained conditional. No selector was trained for that comparison, and no confirmation data were used. This development screen supports a finding about the task. It cannot establish an advantage for a learned memory method.

## What the robot does

In this modified FetchSlide-v4 simulation, the robot first pushes individual pucks and measures axial travel and integrated contact impulse. It must then choose one near and one far puck for a single fixed stroke. The first puck strikes the second. Pair loading and resetting are external simulator operations. The choice is final once the parts are loaded. The same arm servo operates in every condition.

**Success means reaching a window at tick 26, 1.04 seconds after the stroke begins.** Rest is unverified. In the original development bank, the far puck moved more than 1 mm during the final 40 ms in 353 of 371 successful 150 mm deliveries. The [physics audit](physics_audit.json) reproduced one joint trace and one solo trace per original development fixture exactly. Its independent replay covered the original bank only. The [catalog collector](../../scripts/evaluate/fetch_pairing_grades.py) separately repeated two joint deliveries per fixture.

## Qualification results

The [E3 criteria](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) require a full-history gain of at least 15 percentage points over recent only, recovery of at least 70% of that gain by a feasible causal reference, and at least ten points between the reference and the strongest eligible simple control. Recovery equals (reference − recent) / (full − recent).

| Development task | Recent | Full | Two-record reference | Recovery | Control sufficient to reject |
|---|---:|---:|---:|---:|---|
| [Four by four](screen.json) | 9.06% | 30.91% | 27.49% | 84.4% | 23.55% compact transfer classes |
| [Eight by eight](rack_panel.json) | 10.82% | 68.64% | 64.61% | 93.0% | 65.56% best potential partner |
| [Catalog pickup](pickup_panel.json) | 7.58% | 91.16% | 74.67% | 80.3% | 67.57% one-event lookahead |
| [Catalog offset](offset_panel.json) | 5.25% | 88.02% | 75.82% | 85.3% | 67.20% one-event lookahead |

1. The [initial screen](protocol.md) offered 16 combinations and scored the far puck at 150 ± 20 mm in 3D. The compact control already reduced the lead to 3.94 points. A separate [endpoint matching check](early.md) reached 28.49%. Revealing a 140 or 160 mm order late also left matching competitive.
2. The [larger rack](rack.md) offered 64 combinations and required both pucks to advance into axial windows of 320 and 220 mm, each ±50 mm. The robot inspected all near items before the far items. Keeping the near item with the highest possible predicted success and choosing its best observed partner sufficed. The reference lead was −0.95 points [−10.10, 8.04].
3. The [catalog](grades.md) replaced continuous stock with 16 nominal material grades per role and independent ±3% variation. The [protocol](catalog.md) sampled eight parts per role and narrowed both windows to ±30 mm. The near target was 280 mm for pickup or 320 mm for the offset sensitivity. The far target was 170 mm. Reference leads were 7.10 points [4.33, 9.85] and 8.62 points [6.97, 10.29]. Both miss the point threshold.

The [additional threshold audit](threshold.md) explains why a long planning horizon was hard to justify here. With the same two near items retained, delaying commitment until predicted success reached 50% and restricting which pairs could survive improved coverage by 15.77 points for pickup and 14.15 for offset. A single peak-based version finished within 1.28 and 3.88 points of the reference, respectively. This exploratory check leaves the original decisions unchanged.

## Boundaries and evidence

- Each selector keeps two bytes including slot addresses. The current measurement and clock are public. The frozen world model estimates joint success from quantized solo measurements. It uses training priors for missing items. No hidden material parameters or future contacts enter the selector.
- The reference optimizes predicted success by a backward recursion under independent training arrivals. Real inspections sample without replacement. The reference is feasible and approximate. The separate state diagnostic chooses using measured outcomes. On pickup it reached 99.74%, compared with 91.16% from all observable measurements.
- Random slot assignments and common recent observations make the exact expected value of a fixed pair the fixture average. Feedback after commitment cannot change the selected pair. The larger panels also check an empty-input planner, fixed positions, reservoir, extreme measurements, per-role choices, matching, coverage, compact estimates and two-byte recurrent controls. The three-seed GRU means were 14.53%, 10.62% and 9.21% for rack, pickup and offset. Stronger explicit controls determined the outcome.
- Intervals use 20,000 paired resamples of 64 whole development fixtures, keeping all 128 assignments together. The first two screens share the [original development bank](dev.json) with [128 training fixtures](train.json). Catalog pickup and offset share [64 fresh development fixtures](recheck.json) with [48 manufacturing fixtures](manufacture.json). These are dependent exploratory screens. [Training pilots](early.md) and the [catalog search](catalog_pilot.json) document task selection.
- The [qualification and cost utility](../../scripts/aggregate_results/fetch_pairing_costs.py) checks the three GRU receipts against each saved panel, averages seeds 17, 29 and 43 within fixture and includes that mean among eligible controls. All three 64-action panels fail, so the cost builder stays inactive.

| Recurrent control receipts | Seed 17 | Seed 29 | Seed 43 |
|---|---|---|---|
| Rack | [17](rack_gru17.json) | [29](rack_gru29.json) | [43](rack_gru43.json) |
| Catalog pickup | [17](pickup_gru17.json) | [29](pickup_gru29.json) | [43](pickup_gru43.json) |
| Catalog offset | [17](offset_gru17.json) | [29](offset_gru29.json) | [43](offset_gru43.json) |
