# Training pilot for successive deliveries from one inventory

## Question

Does saving evidence about a later order require a longer planning horizon when every part can only be used once? In the [single-delivery pilot](../fetch_pairing_late_20261219/README.md) a one-step continuation nearly matched full planning. Here the first choice removes its two pucks from the second choice. This is a [physical qualification diagnostic](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification), prior to fitting any retention policy.

## Source and design

Use only the [original catalog manufacturing bank](../fetch_pairing_20261214/grades.md), which has already informed task design. Keep seeds 72500–72531 for estimating the sensor codebook, response probabilities and future inspection frequencies. Keep 72532–72547 as training-pilot fixtures. Generate 128 permutations per pilot fixture from seed 191219. For each inventory use the first four near and four far parts sampled uniformly without replacement per role, near inspections first. Never open development or confirmation outcome banks. Keep both requests and all inventory permutations together in each of the 16 fixture groups, resampling these groups 20,000 times with seed 191223 for descriptive 95% intervals conditional on the estimate.

Use the same frozen calibration and launch definitions as [the catalog](../fetch_pairing_20261214/catalog.md). The only observation per inspected part is its four-bit quantized solo travel and impulse, with four address bits. The clock and public order are known. The outcome table uses the existing 16-centroid quantization and Gaussian smoothing with twice the normalized centroid coordinates. Budgeted policies get 16 persistent bits. The public available-address mask reveals which parts were physically consumed during the first shipment. Calibration includes no goals beyond the common first request.

1. Use the original 280 mm near, 170 mm far order with ±30 mm axial tolerances, contact and workspace checks at tick 26. Choose one of 16 joint launches after eight inspections.
2. Remove both parts and expose their unavailable addresses. Then reveal the second request, equiprobably the same order or the 320 mm near, 170 mm far variant. Choose one of nine remaining pairings. Both branches start at the same re-seated robot configuration, with the same fixed servo. Each is a recorded simulator trajectory. No physical dynamics carry over between them. The coupling is the depleted inventory.
3. Score the mean fraction of successful deliveries over both orders. Also report first and second success and the probability of delivering both. No tuning of goals, tolerance or score after viewing the pilot.

## Information and retention

Let P_g(a) be the estimated success of pair a for request g, using calibration tokens for stored parts and training marginals for missing parts. The common planner picks one first pair a maximizing

$$
\tfrac12 P_0(a) + \tfrac14\sum_{g=0}^1 \max_{b \text{ disjoint from } a} P_g(b).
$$

It then chooses the best available b for the revealed request. Ties use the first address. The first landing is observable but the fixed table does not update other parts from that measurement. Measure the control that optimizes the first request greedily and then makes the best feasible second decision. For the physical information ceiling substitute measured binary outcomes in the same planner. For the recent-only value average each request over the inventory. Without calibration information, conditional on even the identity and response of both used parts, the nine remaining choices are exchangeable under random assignments. The expected success of a common first and any reactive second choice therefore equals this average before assignments. Report the fraction of sampled inventories with no universally optimal common policy under all reassignments.

Use the two-order value as the final score of a two-record bank. Apply the frozen finite-horizon planning recursion for the remaining independent arrivals by role. It is a feasible reference under the actual without-replacement sampling. Compare with goal-known-in-advance planning, FIFO, first and last contacts, coverage, reservoir, observed response extremes, immediate evaluation, one- and two-event planning, half-probability partner commitment, and compact two-bit summaries per item. All causal write policies must preserve one common pair or state across both possible second orders. The final two decisions always respect the depleted inventory. Grant an upper bound access to all eight sensor codes and all measured outcomes, choosing whichever of the 28 final pairs yields the best return from the same frozen planner before the second request is known.

Check the 15-point full-history gain, 70% causal recovery and 10-point lead over the strongest assessed eligible alternative. A failed screen stops this design. A pass would only justify the remaining E3 controls and a fresh, locked development comparison, including a trained recurrent and task-specific register competitor. No matched learned-eviction performance claim is possible here.
