# Two slots, different evidence

For the observed-future adapter on clean PushT, supplying one marked frame and a recent unmarked frame gave lower final error than two marked frames. The ordering reversed with distractors. It also reversed for the imitation-trained selector's adapter. The unadapted world model showed no clear difference with distractors.

[Design](content_plan.md) · [Full scores and seed data](content.json) · [Matched training](README.md)

This diagnostic uses privileged timing only after fitting. The one-marked pair includes the first marked frame and the most recently expired frame. The two-marked pair includes the first and last marked frames. Changing the second slot changes the age and the visual content together. A sibling swap changes content while keeping the timestamps and recent inputs fixed. These prescribed contexts are feasible, with no guarantee of optimality.

## Last pre-push query

| Variant | Adapter training | Masked | One | Two | One minus two [95%] | One minus swap [95%] | Two minus swap [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Full history | 0.6546 | 0.4531 | 0.5614 | -0.1083 [-0.1306, -0.0845] | -0.4599 [-0.5133, -0.4051] | -0.2200 [-0.2510, -0.1888] |
| Clean | Fixed mixture | 0.6704 | 0.6121 | 0.6844 | -0.0723 [-0.1004, -0.0438] | -0.3075 [-0.3460, -0.2681] | -0.1239 [-0.1443, -0.1042] |
| Clean | Observed selector | 0.6864 | 0.5378 | 0.6136 | -0.0757 [-0.0920, -0.0581] | -0.4579 [-0.5116, -0.4032] | -0.2986 [-0.3368, -0.2602] |
| Clean | Imitation selector | 0.6811 | 0.5364 | 0.6206 | -0.0842 [-0.1024, -0.0652] | -0.4599 [-0.5123, -0.4063] | -0.2948 [-0.3311, -0.2581] |
| Distractors | Full history | 0.6174 | 0.4879 | 0.5091 | -0.0212 [-0.0454, +0.0026] | -0.3169 [-0.3677, -0.2700] | -0.2583 [-0.2968, -0.2219] |
| Distractors | Fixed mixture | 0.5730 | 0.5140 | 0.5181 | -0.0041 [-0.0189, +0.0115] | -0.2003 [-0.2394, -0.1635] | -0.1692 [-0.1989, -0.1416] |
| Distractors | Observed selector | 0.6635 | 0.4913 | 0.4543 | +0.0370 [+0.0085, +0.0657] | -0.4528 [-0.5385, -0.3716] | -0.4396 [-0.5143, -0.3694] |
| Distractors | Imitation selector | 0.6597 | 0.4910 | 0.4575 | +0.0335 [+0.0046, +0.0627] | -0.4533 [-0.5426, -0.3694] | -0.4379 [-0.5142, -0.3671] |

## Twenty frames earlier

| Variant | Adapter training | Masked | One | Two | One minus two [95%] | One minus swap [95%] | Two minus swap [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Full history | 0.8333 | 0.9116 | 0.8736 | +0.0380 [+0.0194, +0.0565] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| Clean | Fixed mixture | 0.5207 | 0.4705 | 0.4584 | +0.0121 [-0.0062, +0.0282] | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |
| Clean | Observed selector | 0.5433 | 0.5101 | 0.4391 | +0.0711 [+0.0579, +0.0844] | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |
| Clean | Imitation selector | 0.5546 | 0.5129 | 0.4339 | +0.0790 [+0.0655, +0.0927] | -0.0000 [-0.0000, -0.0000] | +0.0000 [-0.0000, +0.0000] |
| Distractors | Full history | 0.7986 | 0.8201 | 0.8159 | +0.0043 [-0.0067, +0.0152] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| Distractors | Fixed mixture | 0.6821 | 0.7023 | 0.6996 | +0.0026 [-0.0033, +0.0088] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| Distractors | Observed selector | 0.7094 | 0.7118 | 0.6957 | +0.0161 [+0.0097, +0.0229] | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |
| Distractors | Imitation selector | 0.7094 | 0.7135 | 0.6967 | +0.0167 [+0.0106, +0.0231] | -0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |

Torch 26495944 scored the original development episodes. The paired 95% intervals resample 32 families, grouping all three siblings and three fitted seeds together. No new fitting, confirmation data or physical control outcomes enter these diagnostic comparisons.
