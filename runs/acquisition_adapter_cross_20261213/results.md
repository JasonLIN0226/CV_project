# Which selector benefits from adapting the world model?

[Design](protocol.md) · [Paired estimates, intervals and seed effects](paired.json)

Each row holds the world model fixed and changes the deployed selector. The first four differences subtract imitation from observed-future selection. The next compares the two systems when each uses its own adapted model. The gain interaction subtracts the imitation change from the observed change, with negative values favoring observed-future selection. The earlier clock precedes the final query by 20 frames.

These are development observations conditional on three paired fits. Intervals resample 32 physical families, keeping siblings and fitted seeds together. Both arms receive the same new adapter training against real futures. The original selector targets differ. The experiment measures forecast accuracy under recorded actions.

## v5c

| Adapter training | Observed final | Imitation final | Observed earlier | Imitation earlier |
|---|---:|---:|---:|---:|
| Unchanged | 0.49625 | 0.50231 | 0.82249 | 0.82158 |
| Fixed histories | 0.51168 | 0.51617 | 0.70471 | 0.70438 |
| Observed policy | 0.45517 | 0.46131 | 0.70105 | 0.70209 |
| Imitation policy | 0.45720 | 0.46092 | 0.70216 | 0.70241 |

| Difference in MSE | Final [95%] | Earlier [95%] |
|---|---:|---:|
| orig common model | -0.00606 [-0.01974, +0.00735] | +0.00091 [-0.00391, +0.00550] |
| fixed common model | -0.00450 [-0.01486, +0.00567] | +0.00033 [-0.00272, +0.00314] |
| obs common model | -0.00614 [-0.02622, +0.01273] | -0.00104 [-0.00561, +0.00225] |
| imit common model | -0.00372 [-0.02281, +0.01456] | -0.00025 [-0.00447, +0.00297] |
| Each adapted to its own selector | -0.00575 [-0.02524, +0.01290] | -0.00136 [-0.00539, +0.00190] |
| Difference in adaptation gains | +0.00031 [-0.01219, +0.01292] | -0.00227 [-0.00624, +0.00149] |
| Observed deployment, own minus other training | -0.00203 [-0.00599, +0.00184] | -0.00111 [-0.00234, +0.00003] |
| Imitation deployment, own minus other training | -0.00039 [-0.00508, +0.00431] | +0.00032 [-0.00092, +0.00152] |
| Average matched minus crossed training | -0.00121 [-0.00305, +0.00061] | -0.00040 [-0.00086, +0.00001] |
| Observed minus masked | -0.20835 [-0.26076, -0.15824] | -0.00839 [-0.01961, +0.00297] |
| Observed minus sibling swap | -0.44848 [-0.53430, -0.36845] | -0.00054 [-0.00155, +0.00043] |
| Observed minus fixed training | -0.05651 [-0.07982, -0.03341] | -0.00366 [-0.01130, +0.00416] |
| Observed minus original | -0.04109 [-0.06435, -0.01842] | -0.12145 [-0.13864, -0.10351] |
| Observed minus updated A6 empty | -0.12129 [-0.16163, -0.08203] | +0.02849 [+0.01961, +0.03820] |
| Observed minus updated A-empty | -0.11108 [-0.15109, -0.07204] | +0.01061 [-0.00133, +0.02375] |
| Imitation minus masked | -0.19880 [-0.24637, -0.15354] | -0.00702 [-0.01785, +0.00392] |
| Imitation minus sibling swap | -0.42954 [-0.50198, -0.36054] | -0.00154 [-0.00352, +0.00019] |
| Imitation minus fixed training | -0.05526 [-0.07611, -0.03355] | -0.00197 [-0.00964, +0.00595] |
| Imitation minus original | -0.04140 [-0.06352, -0.01864] | -0.11917 [-0.13662, -0.10129] |
| Imitation minus updated A6 empty | -0.11554 [-0.15115, -0.07978] | +0.02985 [+0.02085, +0.03959] |
| Imitation minus updated A-empty | -0.10533 [-0.14101, -0.06957] | +0.01197 [+0.00062, +0.02469] |

The joint criterion for a benefit of observed-future supervision was not met. Maximum absolute drift from the earlier adapter run was 0.

## v5b

| Adapter training | Observed final | Imitation final | Observed earlier | Imitation earlier |
|---|---:|---:|---:|---:|
| Unchanged | 0.53086 | 0.54469 | 0.88717 | 0.88929 |
| Fixed histories | 0.66945 | 0.67822 | 0.46173 | 0.46068 |
| Observed policy | 0.60177 | 0.61264 | 0.46854 | 0.46989 |
| Imitation policy | 0.60131 | 0.61224 | 0.47037 | 0.46937 |

| Difference in MSE | Final [95%] | Earlier [95%] |
|---|---:|---:|
| orig common model | -0.01383 [-0.03063, +0.00312] | -0.00213 [-0.01711, +0.01245] |
| fixed common model | -0.00877 [-0.02784, +0.01041] | +0.00105 [-0.01062, +0.01238] |
| obs common model | -0.01087 [-0.02814, +0.00724] | -0.00136 [-0.01035, +0.00836] |
| imit common model | -0.01093 [-0.02816, +0.00707] | +0.00101 [-0.00860, +0.01146] |
| Each adapted to its own selector | -0.01047 [-0.02816, +0.01033] | -0.00083 [-0.01450, +0.01219] |
| Difference in adaptation gains | +0.00336 [-0.01369, +0.02555] | +0.00130 [-0.00901, +0.01230] |
| Observed deployment, own minus other training | +0.00046 [-0.00644, +0.00829] | -0.00184 [-0.00890, +0.00405] |
| Imitation deployment, own minus other training | -0.00040 [-0.00775, +0.00623] | -0.00053 [-0.00686, +0.00650] |
| Average matched minus crossed training | +0.00003 [-0.00173, +0.00178] | -0.00118 [-0.00334, +0.00060] |
| Observed minus masked | -0.08461 [-0.13176, -0.03521] | -0.07481 [-0.11361, -0.03869] |
| Observed minus sibling swap | -0.31601 [-0.36780, -0.26669] | +0.00399 [-0.00301, +0.01206] |
| Observed minus fixed training | -0.06768 [-0.08888, -0.04820] | +0.00681 [-0.00932, +0.02279] |
| Observed minus original | +0.07092 [+0.03015, +0.11598] | -0.41863 [-0.49843, -0.34610] |
| Observed minus updated A6 empty | -0.13614 [-0.17041, -0.10072] | +0.06084 [+0.03759, +0.08485] |
| Observed minus updated A-empty | -0.04817 [-0.09410, +0.00091] | -0.15145 [-0.20038, -0.10642] |
| Imitation minus masked | -0.06888 [-0.11133, -0.02360] | -0.08521 [-0.12436, -0.04985] |
| Imitation minus sibling swap | -0.29837 [-0.34185, -0.25507] | +0.00175 [-0.00508, +0.00921] |
| Imitation minus fixed training | -0.06598 [-0.09173, -0.04282] | +0.00869 [-0.01330, +0.03236] |
| Imitation minus original | +0.06756 [+0.03427, +0.10491] | -0.41993 [-0.50239, -0.34612] |
| Imitation minus updated A6 empty | -0.12567 [-0.15613, -0.09190] | +0.06167 [+0.03706, +0.08638] |
| Imitation minus updated A-empty | -0.03771 [-0.07931, +0.00754] | -0.15062 [-0.19907, -0.10806] |

The joint criterion for a benefit of observed-future supervision was not met. Maximum absolute drift from the earlier adapter run was 0.

