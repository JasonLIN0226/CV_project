# Does keeping evidence now depend on future deletion decisions?

These are interventions on previously fitted exact-DP policies. The latest cue is forced in or out. Later decisions mix the original policy with a version forbidden to drop this item. The same histories are held fixed across protection strengths. No retraining or extra information enters the deployed method.

This follow-up uses all 32 reused development families. It is exploratory and separate from the initial training panel. Both variants include all siblings and three fixed reader–actor seed pairs. Paired percentile intervals (20,000 family draws) describe this panel only. A one-slot reader and selector are tested without resizing their learned weights. Shorter horizons score the actual forecasts at the earlier query, so timing also changes the target.

Positive final benefit means forcing the cue in improved the terminal prediction. A positive early penalty means it worsened earlier predictions. Mixed gain is half the difference. Survival tracks the specific final marked observation.

## v5b · mixed policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | +0.0000 | +0.0049 | -0.0025 [-0.0029, -0.0020] |
| standard | 0.25 | 0.0000 | +0.0000 | +0.0064 | -0.0032 [-0.0037, -0.0027] |
| standard | 0.50 | 0.0000 | +0.0000 | +0.0094 | -0.0047 [-0.0055, -0.0039] |
| standard | 0.75 | 0.0000 | +0.0000 | +0.0184 | -0.0092 [-0.0107, -0.0076] |
| standard | 1.00 | 1.0000 | +0.2113 | +0.1629 | +0.0242 [-0.0006, +0.0483] |
| natural | 0.00 | 0.0000 | +0.0000 | +0.0051 | -0.0025 [-0.0030, -0.0021] |
| natural | 0.25 | 0.0000 | +0.0000 | +0.0066 | -0.0033 [-0.0038, -0.0027] |
| natural | 0.50 | 0.0000 | +0.0000 | +0.0096 | -0.0048 [-0.0056, -0.0039] |
| natural | 0.75 | 0.0000 | +0.0000 | +0.0186 | -0.0093 [-0.0108, -0.0076] |
| natural | 1.00 | 1.0000 | +0.2113 | +0.1630 | +0.0242 [-0.0006, +0.0482] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.1415 [-0.1663, -0.1156] |
| 10 | -0.1693 [-0.1969, -0.1400] |
| 20 | -0.1912 [-0.2225, -0.1586] |
| Full | +0.0267 [+0.0021, +0.0507] |

## v5b · mixed policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | -0.0000 | +0.0033 | -0.0017 [-0.0021, -0.0012] |
| standard | 0.25 | 0.0000 | -0.0001 | +0.0044 | -0.0022 [-0.0028, -0.0017] |
| standard | 0.50 | 0.0000 | -0.0001 | +0.0065 | -0.0033 [-0.0040, -0.0025] |
| standard | 0.75 | 0.0000 | -0.0001 | +0.0128 | -0.0064 [-0.0079, -0.0048] |
| standard | 1.00 | 1.0000 | +0.2038 | +0.1155 | +0.0442 [+0.0191, +0.0678] |
| natural | 0.00 | 0.0000 | -0.0000 | +0.0036 | -0.0018 [-0.0023, -0.0014] |
| natural | 0.25 | 0.0000 | -0.0001 | +0.0047 | -0.0024 [-0.0029, -0.0018] |
| natural | 0.50 | 0.0000 | -0.0001 | +0.0067 | -0.0034 [-0.0042, -0.0026] |
| natural | 0.75 | 0.0000 | -0.0001 | +0.0131 | -0.0066 [-0.0080, -0.0050] |
| natural | 1.00 | 1.0000 | +0.2038 | +0.1157 | +0.0440 [+0.0191, +0.0676] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0988 [-0.1212, -0.0739] |
| 10 | -0.1216 [-0.1472, -0.0933] |
| 20 | -0.1409 [-0.1696, -0.1102] |
| Full | +0.0459 [+0.0209, +0.0693] |

## v5b · terminal policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.6667 | +0.1433 | +0.1162 | +0.0135 [-0.0036, +0.0300] |
| standard | 0.25 | 0.6667 | +0.1433 | +0.1176 | +0.0128 [-0.0043, +0.0293] |
| standard | 0.50 | 0.6669 | +0.1433 | +0.1204 | +0.0115 [-0.0058, +0.0281] |
| standard | 0.75 | 0.6772 | +0.1455 | +0.1282 | +0.0086 [-0.0091, +0.0258] |
| standard | 1.00 | 1.0000 | +0.2112 | +0.1617 | +0.0248 [-0.0001, +0.0489] |
| natural | 0.00 | 0.6667 | +0.0000 | +0.0055 | -0.0027 [-0.0065, +0.0008] |
| natural | 0.25 | 0.6667 | +0.0000 | +0.0067 | -0.0033 [-0.0071, +0.0002] |
| natural | 0.50 | 0.6669 | +0.0001 | +0.0092 | -0.0046 [-0.0084, -0.0009] |
| natural | 0.75 | 0.6772 | +0.0022 | +0.0167 | -0.0072 [-0.0115, -0.0032] |
| natural | 1.00 | 1.0000 | +0.0680 | +0.0498 | +0.0091 [-0.0004, +0.0181] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0309 [-0.0380, -0.0233] |
| 10 | -0.0458 [-0.0553, -0.0356] |
| 20 | -0.0555 [-0.0664, -0.0441] |
| Full | +0.0118 [+0.0034, +0.0201] |

## v5b · terminal policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.6667 | +0.1381 | +0.0808 | +0.0287 [+0.0116, +0.0446] |
| standard | 0.25 | 0.6667 | +0.1381 | +0.0814 | +0.0284 [+0.0112, +0.0444] |
| standard | 0.50 | 0.6667 | +0.1381 | +0.0827 | +0.0277 [+0.0106, +0.0438] |
| standard | 0.75 | 0.6684 | +0.1385 | +0.0866 | +0.0260 [+0.0086, +0.0423] |
| standard | 1.00 | 1.0000 | +0.2037 | +0.1129 | +0.0454 [+0.0202, +0.0691] |
| natural | 0.00 | 0.6667 | +0.0030 | -0.0005 | +0.0018 [-0.0027, +0.0066] |
| natural | 0.25 | 0.6667 | +0.0030 | +0.0001 | +0.0015 [-0.0030, +0.0063] |
| natural | 0.50 | 0.6667 | +0.0030 | +0.0014 | +0.0008 [-0.0037, +0.0058] |
| natural | 0.75 | 0.6684 | +0.0034 | +0.0053 | -0.0010 [-0.0057, +0.0042] |
| natural | 1.00 | 1.0000 | +0.0686 | +0.0316 | +0.0185 [+0.0096, +0.0273] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0276 [-0.0362, -0.0176] |
| 10 | -0.0353 [-0.0454, -0.0237] |
| 20 | -0.0416 [-0.0527, -0.0297] |
| Full | +0.0167 [+0.0080, +0.0252] |

## v5c · mixed policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | +0.0000 | +0.0024 | -0.0012 [-0.0016, -0.0009] |
| standard | 0.25 | 0.0000 | +0.0000 | +0.0032 | -0.0016 [-0.0021, -0.0011] |
| standard | 0.50 | 0.0000 | -0.0000 | +0.0047 | -0.0023 [-0.0030, -0.0016] |
| standard | 0.75 | 0.0000 | +0.0000 | +0.0093 | -0.0047 [-0.0061, -0.0032] |
| standard | 1.00 | 1.0000 | +0.1833 | +0.0832 | +0.0501 [+0.0280, +0.0706] |
| natural | 0.00 | 0.0000 | +0.0000 | +0.0025 | -0.0012 [-0.0016, -0.0009] |
| natural | 0.25 | 0.0000 | +0.0000 | +0.0033 | -0.0016 [-0.0021, -0.0011] |
| natural | 0.50 | 0.0000 | +0.0000 | +0.0048 | -0.0024 [-0.0031, -0.0017] |
| natural | 0.75 | 0.0000 | +0.0000 | +0.0095 | -0.0047 [-0.0061, -0.0033] |
| natural | 1.00 | 1.0000 | +0.1834 | +0.0834 | +0.0500 [+0.0279, +0.0705] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0736 [-0.0952, -0.0516] |
| 10 | -0.0830 [-0.1072, -0.0588] |
| 20 | -0.1037 [-0.1321, -0.0752] |
| Full | +0.0513 [+0.0292, +0.0717] |

## v5c · mixed policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | +0.0000 | +0.0026 | -0.0013 [-0.0017, -0.0009] |
| standard | 0.25 | 0.0000 | +0.0001 | +0.0033 | -0.0016 [-0.0021, -0.0012] |
| standard | 0.50 | 0.0000 | +0.0001 | +0.0047 | -0.0023 [-0.0030, -0.0016] |
| standard | 0.75 | 0.0000 | +0.0001 | +0.0089 | -0.0044 [-0.0058, -0.0030] |
| standard | 1.00 | 1.0000 | +0.1749 | +0.0794 | +0.0477 [+0.0244, +0.0691] |
| natural | 0.00 | 0.0000 | -0.0001 | +0.0029 | -0.0015 [-0.0020, -0.0010] |
| natural | 0.25 | 0.0000 | -0.0000 | +0.0035 | -0.0018 [-0.0023, -0.0013] |
| natural | 0.50 | 0.0000 | -0.0000 | +0.0049 | -0.0025 [-0.0032, -0.0018] |
| natural | 0.75 | 0.0000 | +0.0000 | +0.0092 | -0.0046 [-0.0060, -0.0032] |
| natural | 1.00 | 1.0000 | +0.1748 | +0.0797 | +0.0476 [+0.0244, +0.0688] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0677 [-0.0901, -0.0449] |
| 10 | -0.0775 [-0.1025, -0.0524] |
| 20 | -0.0994 [-0.1278, -0.0704] |
| Full | +0.0490 [+0.0258, +0.0704] |

## v5c · terminal policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.3333 | +0.0618 | +0.0264 | +0.0177 [+0.0100, +0.0249] |
| standard | 0.25 | 0.3333 | +0.0618 | +0.0271 | +0.0174 [+0.0097, +0.0246] |
| standard | 0.50 | 0.3333 | +0.0618 | +0.0283 | +0.0167 [+0.0090, +0.0241] |
| standard | 0.75 | 0.3342 | +0.0620 | +0.0322 | +0.0149 [+0.0069, +0.0225] |
| standard | 1.00 | 1.0000 | +0.1821 | +0.0784 | +0.0518 [+0.0296, +0.0725] |
| natural | 0.00 | 0.3264 | +0.0031 | +0.0007 | +0.0012 [-0.0034, +0.0070] |
| natural | 0.25 | 0.3281 | +0.0032 | +0.0015 | +0.0009 [-0.0038, +0.0066] |
| natural | 0.50 | 0.3299 | +0.0032 | +0.0029 | +0.0002 [-0.0046, +0.0060] |
| natural | 0.75 | 0.3325 | +0.0034 | +0.0069 | -0.0017 [-0.0069, +0.0044] |
| natural | 1.00 | 1.0000 | +0.1236 | +0.0533 | +0.0351 [+0.0187, +0.0503] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0469 [-0.0628, -0.0308] |
| 10 | -0.0543 [-0.0725, -0.0364] |
| 20 | -0.0689 [-0.0893, -0.0489] |
| Full | +0.0339 [+0.0186, +0.0481] |

## v5c · terminal policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.3330 | +0.0601 | +0.0250 | +0.0176 [+0.0098, +0.0250] |
| standard | 0.25 | 0.3331 | +0.0602 | +0.0255 | +0.0173 [+0.0095, +0.0248] |
| standard | 0.50 | 0.3332 | +0.0602 | +0.0266 | +0.0168 [+0.0089, +0.0243] |
| standard | 0.75 | 0.3334 | +0.0602 | +0.0300 | +0.0151 [+0.0070, +0.0229] |
| standard | 1.00 | 1.0000 | +0.1757 | +0.0747 | +0.0505 [+0.0281, +0.0714] |
| natural | 0.00 | 0.3330 | +0.0022 | +0.0008 | +0.0007 [-0.0062, +0.0081] |
| natural | 0.25 | 0.3331 | +0.0022 | +0.0014 | +0.0004 [-0.0065, +0.0079] |
| natural | 0.50 | 0.3332 | +0.0022 | +0.0025 | -0.0001 [-0.0071, +0.0074] |
| natural | 0.75 | 0.3334 | +0.0023 | +0.0059 | -0.0018 [-0.0090, +0.0060] |
| natural | 1.00 | 1.0000 | +0.1178 | +0.0506 | +0.0336 [+0.0143, +0.0511] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0435 [-0.0596, -0.0269] |
| 10 | -0.0505 [-0.0685, -0.0324] |
| 20 | -0.0656 [-0.0857, -0.0456] |
| Full | +0.0329 [+0.0172, +0.0473] |

