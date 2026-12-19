# Does keeping evidence now depend on future deletion decisions?

These are interventions on previously fitted exact-DP policies. The latest cue is forced in or out. Later decisions mix the original policy with a version forbidden to drop this item. The same histories are held fixed across protection strengths. No retraining or extra information enters the deployed method.

The panel contains the first 24 training families, all siblings and three fixed reader–actor seed pairs per variant. Paired percentile intervals (20,000 family draws) describe this panel only. A one-slot reader and selector are tested without resizing their learned weights. Shorter horizons score the actual forecasts at the earlier query, so timing also changes the target.

Positive final benefit means forcing the cue in improved the terminal prediction. A positive early penalty means it worsened earlier predictions. Mixed gain is half the difference. Survival tracks the specific final marked observation.

## v5b · mixed policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | +0.0000 | +0.0070 | -0.0035 [-0.0039, -0.0030] |
| standard | 0.25 | 0.0000 | +0.0000 | +0.0092 | -0.0046 [-0.0052, -0.0040] |
| standard | 0.50 | 0.0000 | +0.0000 | +0.0136 | -0.0068 [-0.0077, -0.0059] |
| standard | 0.75 | 0.0000 | +0.0000 | +0.0270 | -0.0135 [-0.0152, -0.0117] |
| standard | 1.00 | 1.0000 | +0.3955 | +0.2390 | +0.0783 [+0.0642, +0.0951] |
| natural | 0.00 | 0.0000 | +0.0000 | +0.0073 | -0.0036 [-0.0041, -0.0032] |
| natural | 0.25 | 0.0000 | +0.0000 | +0.0095 | -0.0047 [-0.0053, -0.0042] |
| natural | 0.50 | 0.0000 | +0.0000 | +0.0139 | -0.0070 [-0.0078, -0.0061] |
| natural | 0.75 | 0.0000 | +0.0000 | +0.0273 | -0.0136 [-0.0154, -0.0119] |
| natural | 1.00 | 1.0000 | +0.3955 | +0.2393 | +0.0781 [+0.0640, +0.0949] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.2125 [-0.2421, -0.1824] |
| 10 | -0.2435 [-0.2754, -0.2102] |
| 20 | -0.2845 [-0.3193, -0.2492] |
| Full | +0.0817 [+0.0674, +0.0987] |

## v5b · mixed policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | -0.0001 | +0.0055 | -0.0028 [-0.0034, -0.0022] |
| standard | 0.25 | 0.0000 | -0.0000 | +0.0075 | -0.0038 [-0.0045, -0.0030] |
| standard | 0.50 | 0.0000 | -0.0000 | +0.0114 | -0.0057 [-0.0068, -0.0046] |
| standard | 0.75 | 0.0000 | +0.0000 | +0.0231 | -0.0115 [-0.0135, -0.0094] |
| standard | 1.00 | 1.0000 | +0.4012 | +0.2087 | +0.0963 [+0.0841, +0.1124] |
| natural | 0.00 | 0.0000 | -0.0001 | +0.0061 | -0.0031 [-0.0036, -0.0025] |
| natural | 0.25 | 0.0000 | -0.0000 | +0.0080 | -0.0040 [-0.0047, -0.0033] |
| natural | 0.50 | 0.0000 | -0.0000 | +0.0119 | -0.0060 [-0.0070, -0.0049] |
| natural | 0.75 | 0.0000 | +0.0000 | +0.0236 | -0.0118 [-0.0138, -0.0097] |
| natural | 1.00 | 1.0000 | +0.4012 | +0.2092 | +0.0960 [+0.0838, +0.1121] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.1819 [-0.2140, -0.1489] |
| 10 | -0.2107 [-0.2456, -0.1741] |
| 20 | -0.2526 [-0.2904, -0.2137] |
| Full | +0.0990 [+0.0867, +0.1153] |

## v5b · terminal policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.6667 | +0.2636 | +0.1630 | +0.0503 [+0.0406, +0.0618] |
| standard | 0.25 | 0.6667 | +0.2636 | +0.1653 | +0.0492 [+0.0395, +0.0606] |
| standard | 0.50 | 0.6669 | +0.2637 | +0.1698 | +0.0469 [+0.0374, +0.0582] |
| standard | 0.75 | 0.6770 | +0.2677 | +0.1825 | +0.0426 [+0.0332, +0.0537] |
| standard | 1.00 | 1.0000 | +0.3955 | +0.2374 | +0.0791 [+0.0650, +0.0959] |
| natural | 0.00 | 0.6667 | +0.0008 | +0.0046 | -0.0019 [-0.0046, +0.0007] |
| natural | 0.25 | 0.6667 | +0.0008 | +0.0065 | -0.0029 [-0.0057, -0.0002] |
| natural | 0.50 | 0.6669 | +0.0009 | +0.0107 | -0.0049 [-0.0079, -0.0020] |
| natural | 0.75 | 0.6769 | +0.0049 | +0.0229 | -0.0090 [-0.0124, -0.0057] |
| natural | 1.00 | 1.0000 | +0.1327 | +0.0772 | +0.0278 [+0.0226, +0.0336] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0514 [-0.0593, -0.0434] |
| 10 | -0.0723 [-0.0825, -0.0618] |
| 20 | -0.0912 [-0.1035, -0.0791] |
| Full | +0.0297 [+0.0251, +0.0351] |

## v5b · terminal policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.6667 | +0.2674 | +0.1406 | +0.0634 [+0.0551, +0.0743] |
| standard | 0.25 | 0.6667 | +0.2674 | +0.1419 | +0.0628 [+0.0545, +0.0736] |
| standard | 0.50 | 0.6667 | +0.2674 | +0.1445 | +0.0615 [+0.0533, +0.0722] |
| standard | 0.75 | 0.6683 | +0.2681 | +0.1522 | +0.0579 [+0.0499, +0.0684] |
| standard | 1.00 | 1.0000 | +0.4012 | +0.2061 | +0.0975 [+0.0854, +0.1136] |
| natural | 0.00 | 0.6667 | +0.0012 | +0.0036 | -0.0012 [-0.0041, +0.0016] |
| natural | 0.25 | 0.6667 | +0.0012 | +0.0048 | -0.0018 [-0.0048, +0.0009] |
| natural | 0.50 | 0.6667 | +0.0012 | +0.0074 | -0.0031 [-0.0061, -0.0003] |
| natural | 0.75 | 0.6683 | +0.0019 | +0.0152 | -0.0066 [-0.0099, -0.0035] |
| natural | 1.00 | 1.0000 | +0.1350 | +0.0690 | +0.0330 [+0.0277, +0.0391] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0563 [-0.0668, -0.0455] |
| 10 | -0.0673 [-0.0791, -0.0548] |
| 20 | -0.0823 [-0.0953, -0.0686] |
| Full | +0.0341 [+0.0300, +0.0394] |

## v5c · mixed policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | -0.0000 | +0.0032 | -0.0016 [-0.0019, -0.0013] |
| standard | 0.25 | 0.0000 | -0.0000 | +0.0043 | -0.0022 [-0.0025, -0.0018] |
| standard | 0.50 | 0.0000 | -0.0000 | +0.0065 | -0.0033 [-0.0038, -0.0027] |
| standard | 0.75 | 0.0000 | +0.0000 | +0.0133 | -0.0066 [-0.0076, -0.0056] |
| standard | 1.00 | 1.0000 | +0.3512 | +0.1240 | +0.1136 [+0.0966, +0.1327] |
| natural | 0.00 | 0.0000 | -0.0000 | +0.0034 | -0.0017 [-0.0020, -0.0014] |
| natural | 0.25 | 0.0000 | -0.0000 | +0.0045 | -0.0022 [-0.0026, -0.0019] |
| natural | 0.50 | 0.0000 | -0.0000 | +0.0067 | -0.0034 [-0.0038, -0.0028] |
| natural | 0.75 | 0.0000 | +0.0000 | +0.0135 | -0.0067 [-0.0077, -0.0057] |
| natural | 1.00 | 1.0000 | +0.3512 | +0.1241 | +0.1136 [+0.0965, +0.1326] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.1080 [-0.1251, -0.0901] |
| 10 | -0.1279 [-0.1472, -0.1075] |
| 20 | -0.1521 [-0.1741, -0.1290] |
| Full | +0.1153 [+0.0981, +0.1344] |

## v5c · mixed policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.0000 | +0.0000 | +0.0034 | -0.0017 [-0.0020, -0.0013] |
| standard | 0.25 | 0.0000 | +0.0000 | +0.0046 | -0.0023 [-0.0026, -0.0018] |
| standard | 0.50 | 0.0000 | +0.0000 | +0.0070 | -0.0035 [-0.0040, -0.0029] |
| standard | 0.75 | 0.0000 | +0.0000 | +0.0144 | -0.0072 [-0.0082, -0.0060] |
| standard | 1.00 | 1.0000 | +0.3590 | +0.1353 | +0.1118 [+0.0968, +0.1292] |
| natural | 0.00 | 0.0000 | -0.0000 | +0.0034 | -0.0017 [-0.0020, -0.0014] |
| natural | 0.25 | 0.0000 | +0.0000 | +0.0046 | -0.0023 [-0.0027, -0.0019] |
| natural | 0.50 | 0.0000 | +0.0000 | +0.0071 | -0.0035 [-0.0040, -0.0030] |
| natural | 0.75 | 0.0000 | +0.0000 | +0.0144 | -0.0072 [-0.0082, -0.0061] |
| natural | 1.00 | 1.0000 | +0.3590 | +0.1354 | +0.1118 [+0.0967, +0.1291] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.1168 [-0.1350, -0.0972] |
| 10 | -0.1377 [-0.1573, -0.1169] |
| 20 | -0.1660 [-0.1888, -0.1420] |
| Full | +0.1135 [+0.0984, +0.1309] |

## v5c · terminal policy · 2 slots

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.3333 | +0.1172 | +0.0444 | +0.0364 [+0.0307, +0.0430] |
| standard | 0.25 | 0.3333 | +0.1172 | +0.0454 | +0.0359 [+0.0302, +0.0425] |
| standard | 0.50 | 0.3333 | +0.1172 | +0.0474 | +0.0349 [+0.0292, +0.0415] |
| standard | 0.75 | 0.3342 | +0.1176 | +0.0534 | +0.0321 [+0.0262, +0.0387] |
| standard | 1.00 | 1.0000 | +0.3517 | +0.1225 | +0.1146 [+0.0975, +0.1337] |
| natural | 0.00 | 0.3286 | +0.0027 | +0.0068 | -0.0020 [-0.0041, +0.0001] |
| natural | 0.25 | 0.3298 | +0.0027 | +0.0077 | -0.0025 [-0.0046, -0.0004] |
| natural | 0.50 | 0.3310 | +0.0027 | +0.0097 | -0.0035 [-0.0056, -0.0013] |
| natural | 0.75 | 0.3330 | +0.0031 | +0.0158 | -0.0063 [-0.0086, -0.0040] |
| natural | 1.00 | 1.0000 | +0.2373 | +0.0849 | +0.0762 [+0.0654, +0.0881] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0665 [-0.0763, -0.0564] |
| 10 | -0.0812 [-0.0918, -0.0701] |
| 20 | -0.0992 [-0.1120, -0.0856] |
| Full | +0.0782 [+0.0665, +0.0912] |

## v5c · terminal policy · 1 slot

| Initial pool | Protection | Survival | Final benefit | Early penalty | Mixed gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| standard | 0.00 | 0.3287 | +0.1184 | +0.0473 | +0.0356 [+0.0304, +0.0416] |
| standard | 0.25 | 0.3299 | +0.1187 | +0.0484 | +0.0352 [+0.0301, +0.0411] |
| standard | 0.50 | 0.3310 | +0.1190 | +0.0504 | +0.0343 [+0.0293, +0.0402] |
| standard | 0.75 | 0.3324 | +0.1194 | +0.0564 | +0.0315 [+0.0265, +0.0372] |
| standard | 1.00 | 1.0000 | +0.3593 | +0.1333 | +0.1130 [+0.0977, +0.1305] |
| natural | 0.00 | 0.3287 | -0.0011 | -0.0008 | -0.0002 [-0.0032, +0.0036] |
| natural | 0.25 | 0.3299 | -0.0008 | +0.0003 | -0.0006 [-0.0036, +0.0032] |
| natural | 0.50 | 0.3310 | -0.0005 | +0.0024 | -0.0014 [-0.0045, +0.0024] |
| natural | 0.75 | 0.3324 | -0.0001 | +0.0084 | -0.0043 [-0.0075, -0.0002] |
| natural | 1.00 | 1.0000 | +0.2398 | +0.0853 | +0.0773 [+0.0670, +0.0890] |

Change in mixed gain under full protection versus no protection for naturally visited pools.

| Remaining decisions | Difference [95% interval] |
|---|---:|
| 5 | -0.0753 [-0.0862, -0.0640] |
| 10 | -0.0891 [-0.0997, -0.0783] |
| 20 | -0.1085 [-0.1215, -0.0951] |
| Full | +0.0774 [+0.0665, +0.0894] |

