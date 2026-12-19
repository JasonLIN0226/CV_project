# How long should the robot wait for a compatible part?

**A fixed 50% commitment threshold closes much of the gap to the causal reference.** The original [catalog panel](catalog.md) already missed the ten-point criterion against one-event lookahead. This additional check tests why the gap was small. The rule was tried on manufacturing fixtures before inspecting these development scores. It was added after the original panel was defined, so the results are exploratory.

| Two-byte control | Pickup success | Reference lead, pp [95% interval] | Offset success | Reference lead, pp [95% interval] |
|---|---:|---:|---:|---:|
| Causal reference | 74.67% | — | 75.82% | — |
| Original one-event lookahead | 67.57% | 7.10 [4.33, 9.85] | 67.20% | 8.62 [6.97, 10.29] |
| Original coverage | 57.78% | 16.89 [13.93, 19.76] | 56.29% | 19.53 [17.05, 22.01] |
| Threshold with peak | 73.39% | 1.28 [−0.31, 2.84] | 71.94% | 3.88 [2.08, 5.85] |
| Threshold with coverage | 73.55% | 1.12 [−1.62, 3.75] | 70.43% | 5.38 [3.14, 7.78] |
| Threshold with average utility | 72.89% | 1.78 [−1.21, 4.69] | 70.21% | 5.60 [3.27, 8.06] |

The two coverage rows consume identical near-part histories and retain identical near pairs. Changing only how they handle the incoming far parts improves success by **15.77 points** [14.49, 17.05] for pickup and **14.15 points** [11.18, 16.86] for offset. The original rule evaluates each deletion as though inspection ended immediately. The new rule preserves both near options until a plausible match appears, then compares subsequent partners against the incumbent. It also restricts which pair types can be held until the last observation. The difference measures this combined change. The results leave little room to claim that the full recursion is necessary on this task. They do not establish equivalence.

## Decisions and information

The frozen world model supplies the estimated success probability \(h(i,j)\) for near and far sensor symbols \(i,j\). Let \(J\) have the far-symbol distribution measured on manufacturing fixtures. Neither the grades nor the realized future contacts are available to the selector.

1. While inspecting the eight near items, keep two. At each overflow, retain the candidate pair with the highest score. Peak uses \(\max_j h(i,j)+\max_j h(k,j)\). Coverage uses \(\mathbb E_J[\max(h(i,J),h(k,J))]\). Average utility uses \(\mathbb E_J[h(i,J)+h(k,J)]\).
2. For the first seven far items, keep both near options until the better match with the incoming item has predicted success at least 0.5. Then retain that near item and the matching far item. Keep that near item and replace its far partner on an equal or higher predicted score. If both near matches tie at an acceptable score, take the later near item. No two-far pair is allowed during these seven updates.
3. At the last observation compare all three possible retained pairs by the best predicted outcome over the 64 actions. The shared planner integrates unobserved addresses against training priors and chooses the first maximum. An action may include an unretained item. All arms use the same physical counterfactual table to score the selected action.

Only two bytes survive each update. Each holds a four-bit address and a four-bit sensor symbol. The public clock identifies the phase. The fixed world model, ranks and public clock are shared resources. The 50% rule uses no rollout or sampled future, and makes no fitted parameter updates.

## Audit and reproduction

The [script](../../scripts/aggregate_results/fetch_pairing_threshold.py) reads the existing [pickup](pickup_panel.json) and [offset](offset_panel.json) development panels and their saved tables. It reproduces the original reference, coverage and one-event retained tokens, chosen physical actions and per-fixture scores exactly. For all three threshold variants it checks the direct streaming implementation against an independent expression using the existing three-pair update and confirms two distinct retained addresses. Each request uses 64 development fixtures with 128 assignments per fixture. Intervals resample whole fixtures in pairs, with 20,000 draws and seed 191223. They are conditional on the frozen fits. The two requests use the same fixtures. No confirmation data or new simulator launches enter this audit.

Run from the repository root with the Fetch environment active.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python scripts/aggregate_results/fetch_pairing_threshold.py
```

| Saved input | SHA-256 |
|---|---|
| `build/fetch_pairing/rack/pickup.npz` | `b729288fc01f184a40b5016e9e62e212f9f61263ae6b556e72cd362b7e792aed` |
| `build/fetch_pairing/rack/offset.npz` | `3b89faa35b2fe6c44abebb000d32024630110b346a9a5880328141a42bc2a98c` |
