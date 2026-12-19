# Command selection on a CPU

The calibrated near and far records are already encoded. A native call processes all 16 arrivals with 14 sequential deletion decisions, evaluates the same 64 actions with the same decoder and returns the selected action and the retained pair. The primary timing processes all 8,192 original development inventories once per fit in shuffled batches of 512, with paired randomized method order. Repeated-input timing is reported separately in the [raw measurements](timing.json). All 18 table implementations and 45 neural checkpoints reproduced the reference decisions in the development set.

| Implementation | Median µs per inventory | Time relative to fitted future regret |
|---|---:|---:|
| Fitted future regret | 0.0861 | 1.00 |
| Fitted fixed regret | 0.0861 | 1.00 |
| Fitted independent-arrival planner | 0.0839 | 0.97 |
| Peak threshold | 0.0842 | 0.98 |
| Coverage threshold | 0.0844 | 0.98 |
| Full-history imitation network | 5.9430 | 68.99 |
| Exact regret network | 5.9468 | 69.04 |

The paired block-bootstrap timing ratio against the imitation network was 68.99 [67.81, 69.89]. The fitted policy compiles cost orderings to integer ranks, so the deployment advantage comes from implementing small finite value tables. It has no material speed advantage over comparable lookup methods. Static rank storage is 28,672 bytes versus 26,060 bytes for the compiled network. Both add 2,312 bytes for the common decoder, and both keep two bytes of episode state. Timings exclude sensor encoding, physics and robot motion. They cannot establish faster end-to-end task completion. The runtime measured here differs from the earlier audit that timed the entire Python-to-C call for each invocation.

A single observed training run took 0.071 seconds for the fitted future regret table versus 0.019 seconds for the simpler fixed table. Mean neural imitation fitting took 25.88 seconds per fit including warm start. Each used a single CPU thread. These wall times are indicative because concurrent load differed. All share the 48-setup offline dataset and the [cost preparation audit](../fetch_learned_20261219/costs.json), 1.12 seconds including 276,480 pair forecasts, 2,304 full forecasts and verification. The simulator budget per evaluation setup is 32 probes, 256 joint executions and two repeats shared by all methods.
