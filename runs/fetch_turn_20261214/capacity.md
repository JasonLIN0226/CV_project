# How many bits does the decision require?

**Three bits per package suffice for 6,301 of the 6,315 physically attainable successes.** This is an exact finite-bank result with a different known response table for every fixture. Learning a code and a controller that generalize to new fixtures is considerably harder.

[Capacity design](capacity_plan.md) · [Three-bit certificate design](three_bits_plan.md) · [Cover and actions](capacity.json) · [Attained counts and upper bounds](three_bits.json) · [Code intervention](decoding_plan.md) · [Fixed-code results](decoding.json)

![Codes needed to preserve decision quality and performance of trained and ideal systems](capacity.png)

## One correction changes the information requirement

The robot probes eight packages in turn. It makes 64 writes before learning which package to deliver, its orientation and the target angle. Each package has one of 18 equally likely physical settings, independently conditional on the fixture. We give the controller the exact response table of that fixture. It receives the eight recorded calibration bytes for a package one at a time. At delivery, it can choose either a complete push in advance or an initial direction and a continuation based on a measured response six ticks later. Displacement is rounded to 0.5 mm and yaw to 1°. The physical measurements are simulated. The eight-station streams interleave separate trials.

| Choice | Minimum final messages across fixtures | Mean messages | Fixtures where three bits suffice for the optimum |
|---|---:|---:|---:|
| Commit to both strokes | 8–15 | 10.65 | 4 / 48 |
| Allow one correction | 4–11 | 7.33 | 38 / 48 |

In both cases an unrestricted recording of the eight calibration measurements attains the 73.09% perfect-state limit under this privileged decoder. It can support all the same successful actions without necessarily identifying the physical state. Allowing the robot to measure its own first stroke makes fewer distinctions necessary at the time of writing.

## Why the three-bit optimum is exact here

Fix a fixture. Partition its 18 settings into classes with identical eight-byte observations. Fix a goal and a prefix. Within each class, group settings by the tick-six reading under that prefix. Each group must receive one continuation. Its maximum number of successes is the largest column sum of the corresponding binary outcome rows. Sum over readings and then maximize over prefixes, keeping every tied optimum. For a committed push use one constant reading.

A set of classes can share a message without loss when, for each request, a common maximizing prefix exists and every reading shared under that prefix has a common maximizing continuation. These conditions are necessary because a loss in any class cannot be offset by exceeding another class's optimum. They suffice by choosing one such plan per goal. The [solver](../../scripts/aggregate_results/fetch_turn_capacity.py) represents sets of classes by bit masks. For each prefix intersect compatible masks over readings, then take their union over prefix options and intersect across requests. Discard strict subsets as the family of feasible groups is downward closed. The smallest cover by these groups gives the minimum **final** message count m. Overlaps can be assigned to any covering group. The solver checks the count against direct enumeration of all possible code assignments on small random instances.

For eight messages, any deterministic rule loses at least max(0, m − 8) successes. Detach each class with a suboptimal plan and give it a separate optimal message. Each detached class accounts for at least one lost success under uniform settings and requests. A rule losing D successes would therefore induce a lossless code of size at most 8 + D. Randomization independent of the physical draw cannot improve the best deterministic expected score because conditioning on the random tape yields a mixture of deterministic rules.

The [constructive check](../../scripts/aggregate_results/fetch_turn_three_bits.py) first realizes the lossless messages as a causal state machine. Working backward, two observed prefixes can share a state if each next byte that is possible under both leads to the same assigned next state. Combining compatible partial transition rows preserves that property. All 48 corrected constructions need at most seven states before the final update. Where more than eight final messages are needed, greedily merge messages and recompute the best prefix and suffix. Redirect only the last transitions. Greedy merging need not be optimal in general. Here its loss **equals the lower bound on every fixture**, with 14 misses in total. Each stream was also checked against a packed three-byte register over 1,769,472 individual writes.

The 8,640 cases are 48 fixtures × 18 settings × 10 requests for the requested station. Other stations integrate out exactly for independent, fixed-address codes. The resulting optimum is 72.93%, **0.16 points [0.07, 0.27]** below perfect state information. The result assumes a free clock, separate three-bit fields and knowledge of each fixture's calibration and outcome maps. It leaves joint encodings open. Any encoder, including a joint one, is still bounded by 73.09% on the original physical menu.

## Where do the remaining losses come from?

Freeze the actual fitted codes. An idealized controller gets the fixture table and must choose the same first stroke for all settings with the same code and goal. It must choose the same continuation under that stroke, code, resulting measurement and goal. This rescoring preserves the recorded memory exactly. The decomposition follows the ordered comparisons below. All numbers use the original feedback controllers before the [new decision model](decision.md).

| Information | Three-bit filter | Packed GRU |
|---|---:|---:|
| Fitted code and original feedback controller | 62.49% | 61.81% |
| Same code and fixture-specific optimal controller | 69.22% | 70.01% |
| Best three-bit code and controller given the fixture table | 72.93% | 72.93% |
| Perfect state before acting | 73.09% | 73.09% |

For the GRU, replacing the controller at fixed code adds 8.20 points [7.56, 8.86]. Replacing its encoding under that privileged controller adds another 2.92 [2.62, 3.22]. The filter gains 6.74 [5.97, 7.55] and 3.70 [3.06, 4.39] respectively. However, even **without history**, fixture-specific information raises success from 50.51% to 57.78%. The controller comparison includes this distributional knowledge. With the same fixture information on both sides, the fitted GRU code adds 12.23 points over no memory and the filter adds 11.45.

All bounds are conditional on these sensor channels, interventions, requests and simulated outcome tables. Paired intervals use 20,000 resamples of 48 fixtures and condition on the fitted seeds. The fixture-specific controllers are privileged diagnostic tools. They do not qualify the task for learned retention.
