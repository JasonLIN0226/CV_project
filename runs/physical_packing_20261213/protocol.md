# E4 · When should a running physical estimate be compressed?

This exploratory extension was specified before fitting either new control. The [earlier station screen](../roadmap_20261212/physical_e4_protocol.md) found that, under one outcome-model call and 64 persistent bytes for eight stations, eight byte-sized values per station outperformed sixteen four-bit values. The effects of rounding during accumulation and of low-precision storage at retrieval remained confounded.

## Fixed physical choice

Replay the existing three-probe PushT training and development traces in their original order. Group adjacent families into eight paused stations. The request for one station and one rotation arrives after all exploration. Each station has six equally likely mass and inertia combinations. Retain the same 16 candidate pushes, five goals, ±4° tolerance, arena checks and 32-command open-loop execution. Use only the factual training outcomes of the 128 training families. The 32 development families form four independent groups. Reserve all confirmation data.

Use the same RGB pose features, commanded waypoints, public station order and public boundaries as in the earlier test. Each write sees both observed poses in the active transition and its command. The four recent observations and commands of the requested station enter at decision time only. Store no external keys, counts, estimates or past inputs. There is one fitted outcome prediction after the request, with a transient 16 × 5 float64 output. There are no model calls while writing and no new simulator interactions.

## Matched controls

Both writers maintain the same 16 response statistics. Calibrate affine quantizers from training prefix extrema including zero. Use the existing rounding, zero point and clipping rule. Pack all sixteen three-bit codes into exactly six bytes in coordinate order. Both controls use the **same** three-bit code at readout.

- **Round every transition.** Write the six-byte packed response after the initial pose and after every transition. Read it back for each update. Eight stations require 48 bytes.
- **Round at the station boundary.** Write sixteen uint8 values after the initial pose and every transition. At the end of that station, decode once, quantize to three bits per coordinate, pack and discard the active state. The peak is 42 bytes for seven completed stations plus 16 active bytes plus six bytes for the outgoing record, totaling 64. Each station ends with the same six-byte allowance. Arithmetic scratch is transient. Quantizer constants are shared parameters, counted separately.

Fit separate outcome models of identical capacity on the decoded states and recent context. Use 192 ExtraTrees, minimum leaf size two, all features, one CPU thread, seeds 17, 29 and 43, and first maximizing action, as before. Reproduce both previous single-call controls from archived choices. This is a comparison of fitted systems at a common cap and final precision. It changes working precision during exploration. Neither writer is a learned eviction policy.

The primary estimate is success after higher-precision accumulation minus success with three-bit accumulation. A positive lower endpoint supports a loss from repeated coarse rounding under these settings. A negative upper endpoint favors coarse accumulation. Otherwise the direction remains uncertain. Report action disagreement and the gap to the factual ceiling for each control. If any eligible control leaves strictly less than ten points, the E3 margin is impossible on this development table. A larger gap leaves the task unqualified pending the remaining E3 tests.

## Upper bound for two station addresses

At 64 bytes two 24-byte records fit. Give the writer two distinct free addresses chosen in hindsight using the entire factual outcome table, before the target and angle are requested. Grant perfect action choice at each served station. All unserved stations must use the archived recent-only action. If $R_i$ and $C_i$ count successes over the five goals at station $i$ under the fallback and a perfect choice, respectively, then

$$
U = \frac{\sum_{i=1}^{8} R_i + \operatorname{top2sum}_{i=1}^{8}(C_i-R_i)}{40}
\leq \frac{\sum_i R_i}{40} + \frac{2}{8}.
$$

Average over the six independent siblings of each station and each fixed fitted seed. Compute the expected top-two sum exactly by summing the expected number of occupied slots at each positive integer gain threshold from one to five, capped at two. Validate against explicit small products. A legal one-call control exceeding this bound on the sample establishes a limitation of this particular addressed-storage design. Joint codes, information conveyed to the fallback by the allocation, alternate fallbacks, other menus and feedback controllers are outside the bound.

Use equal station, sibling, goal and seed weights. Marginalize unused stations for station-local policies. Retain all eight stations together in each of 20,000 paired group bootstrap draws with seed 12012. Report seed-specific estimates and unadjusted percentile 95% intervals conditional on the fits. Four independent groups give very limited precision. No selector fitting, physical transfer claim or confirmation follows from this comparison.
