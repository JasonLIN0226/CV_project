# When is it safe to compress the evidence from a push?

**Using eight bits per statistic during exploration and packing the finished record into three bits per statistic raised push success by 24.13 percentage points.** Both writers ended with six bytes per object. The more accurate one used up to 16 extra bytes during exploration. Both fit within the same 64-byte cap.

[Design](protocol.md) · [Results and provenance](packing_26510038.json) · [CPU tests and execution](job-26510038.log) · [Implementation](../../scripts/evaluate/physical_packing.py)

Eight independent simulated PushT stations are visited in order. At each station three probes reveal something about the unmarked block's response. Only after visiting every station does the agent learn which block to rotate and by how much. It then gets four recent observations of the requested station and one model call to select among 16 pushes. The model predicts each push's success for each of five angles. Success requires staying in bounds and reaching within four degrees of the target.

## Precision while writing

| History available | Peak bytes | Success | Gap to best factual push, points |
|---|---:|---:|---:|
| Recent only | 0 | 33.19% | 41.60 |
| Round 16 values to three bits at every step | 48 | 39.10% | 35.69 |
| Round 16 values to four bits at every step | 64 | 46.42% | 28.37 |
| Round eight values to eight bits at every step | 64 | 61.46% | 13.33 |
| Round 16 values to eight bits during updates, then store three bits each | 64 | 63.23% | 11.56 |
| Full-history features | Unbounded | 67.33% | 7.47 |
| Best factual action in hindsight | Privileged | 74.79% | 0 |

The two three-bit writers changed the selected action on 55% of cases. The higher-precision writer led by **24.13 points [20.35, 27.92]**. The four group differences were +26.94, +19.44, +21.25 and +28.89 points. The three fitting-seed differences were +25.31, +23.33 and +23.75. Coarse rounding after every update can erase small increments before they accumulate. This test changes the active precision and fits a separate action model to each representation. It does not isolate the effect of any one statistic or measure the benefit of changing the deployed predictor alone.

The 16 running statistics include pose, changes in position and angle, and products with the applied command. Each update sees both observed poses and the commanded waypoint. At peak the second writer holds seven finished records (42 bytes), 16 active bytes and six outgoing bytes. Station order and boundaries are public. Quantizer constants are shared model parameters. The procedure requires this observation and timing interface.

## How far can two addressed records go?

Suppose two slots serve at most two of the eight objects before the late request. Every unserved object must use the archived recent-only action. Grant the writer every factual outcome, free addresses and perfect decisions at the two chosen objects. For object i, let Rᵢ and Cᵢ count successful angles out of five with the fallback and a perfect push, respectively. Even this writer achieves at most

    (sum of Rᵢ + two largest values of Cᵢ − Rᵢ) / 40.

The [exact average](protocol.md#upper-bound-for-two-station-addresses) over all sibling combinations was **51.60%**. The packed summary exceeded it by **11.63 points [9.83, 13.54]**. A joint code, a different fallback, or using another object's record or slot address to influence unserved decisions falls outside this bound. The bound supports distributing information across objects in this specific interface. It cannot rule out learned compression or arbitrary two-frame policies.

## Qualification

The strongest tested one-call summary leaves 11.56 points [9.10, 14.62] to the perfect push on this sample. A ten-point gain over that summary would require at least 73.23% success. The addressed class above cannot deliver it. Other representations remain unresolved. The [earlier eight-call lookup](../roadmap_20261212/physical.md#e4--competing-objects-and-early-requests) uses a different inference budget.

These are fixed, domain-specific writers with learned action models. They do not count as trained retention baselines. All results reuse the original physical development traces, with zero new simulator steps. Intervals resample **only four independent groups** of eight families 20,000 times, conditional on fits. All four differences having the same sign is encouraging, but a two-sided sign test with four nonzero independent differences cannot reach 5% significance. No physical selector or confirmation run is justified by this result alone.
