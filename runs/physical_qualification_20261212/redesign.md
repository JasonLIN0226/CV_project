# Proposed next development screen — a movable payload

**Status** This is a design proposal. A [separate development check](../physical_qualification_slider_20261212/) addresses only the feasibility of the mechanical component. No selector fitting or confirmation run is authorized by these results.

A fixed center of gravity makes evidence from many pushes useful in the same way. Even two independent objects can be represented well with a 32-byte aggregate per object. The next physical question is whether the ordering of responses matters enough that selectively replacing stale evidence improves a later decision.

## One physical change

Keep the two stations, late station and angle disclosure, three probe windows per station, four common recent observations, 16 candidate pushes, 32 commands, ±4° goal tolerance, feasibility checks and 64-byte historical budget. Replace each fixed payload by an unmarked sliding mass on a short internal rail with a friction latch. Sufficient acceleration can dislodge the mass during one probe and it can settle in a different position. A later probe may be weak or approach from another direction. Use a mechanically constrained payload model with explicit momentum exchange. Verify that scripted motion never teleports mass or introduces a visible marker.

A strong early push may identify the old loading condition precisely. A smaller later response may reveal that the loading has changed. A summary that averages all responses can mix incompatible regimes. A capable streaming identifier can also track this change. The design offers a falsifiable comparison with those identifiers and gives no guarantee that retained observations will win.

## Observable evidence and controls

The acquisition interface stays limited to RGB and issued commands, with the same fixed pose extractor. Sample rail friction, initial mass position, push direction and excitation strength independently of target station and angle. Preserve no-shift, early-shift and late-shift trials in their generated proportions. Never screen families for favorable controller outcomes. Use shift times and hidden states only for diagnostic breakdowns. Reject a generator whose recent images, controller script or query timing reveal the answer.

First measure whether the best control action changes under feasible matched interventions. Condition on common recent observations and match the loading prior to the intervention being tested. Report that intervention separately from factual history-based gains. Then run all existing alternatives. Add a recency-weighted response estimate and a change-detecting streaming identifier that resets on large response innovations. Give them the same 64 bytes, including flags, counters and estimates. Fit their parameters on training families only. Evaluate the same visual stop-and-retract controller on every policy. A simple identifier succeeding would be a useful result.

## A causal reference that can beat a fixed rule in principle

Eliminate the restriction that one global fixed-time or contact heuristic must be selected. At each eligible clock form a candidate record from the two latest RGB-derived poses and the intervening commanded waypoint. That is eight float32 values per station. Use fixed station addresses, unconditional first write and no extra stored metadata. Every update compares only the current candidate with that station's record. The observable input to the overwrite rule consists of three bits computed in local block coordinates.

- Does current translation plus a fixed angular-distance term exceed the retained response magnitude?
- Does the signed turn disagree with the retained turn?
- Is the distance between the two local command waypoints below a predetermined threshold?

The eight possible bit triples admit 256 Boolean update maps. Enumerate all maps on training trajectories. All indistinguishable inputs share an update, discarded records stay discarded and the same map applies to both stations and every possible future goal. Fit one pooled reader on training families. Select the map by expected training-split success under the uniform goal distribution and score it on independent development families. Use the same reader for the informed reference, which can select a map per station-goal before writing. This gives exact empirical optimization within a small policy class and only a feasible lower bound on optimal bounded performance. A choice made retrospectively using each family's outcomes is inadmissible.

## Stop conditions

Keep the development gates. Require at least 15 points of matched state value and 15 points of observed full-history gain over recent. Require the causal reference to recover 70% of that gain and beat the strongest simple control by at least 10 points. Pair all comparisons by independent two-station family and report 95% intervals together with the best factual action ceiling. Stop if the new task remains compressible, if the relevant shift is unobservable or if the reference cannot pass. Before any confirmation, freeze parameters, support, splits, seeds, budgets, inference rules, analysis and failure conditions. Only a qualified task warrants the F2 comparison of forecast error and decision regret.
