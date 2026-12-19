# Estimating the costs of later deletions

Three paired seeds in five development kitchens per task. The RGB world model and initial policy are frozen for labelling. All arms improve that policy once on identical sampled prefixes. Greedy commands use verified physical transitions. The primary comparison is critic + KL minus critic. Intervals resample rooms, conditioning on these seeds. [Protocol](../roadmap_20261212/scalability.md) · [Paired estimates and compute](summary.json)

Ranks exclude true pairwise gaps ≤ 0.000001. Predicted ties receive half credit. Survival is the probability that an initial requested-site view still occupies a final slot given that it survived the first drop. The last column allows any view of the requested site under greedy deployment.

Shared training prefixes required 6,912 pool scores. The exact reference used 126,720 additional B0 pool scores (0.41 s). Four continuations for each candidate used 331,776 (0.41 s). The sampled approach evaluates more pools on this small graph. All costs use shared, cached world model outcomes.

Each 360-update actor or critic fit used 15,915,294,720 linear MACs. The critic and KL policies each pay for the critic plus their actor. The 720-update controls match that training budget. Cost evaluation, labels, and optimizer work are separate. Runtime figures are averages across the six CPU jobs.

## Cabinets and drawers

| Cost estimate | Relative MAE | Ranking accuracy | Ranked pairs |
|---|---:|---:|---:|
| Exact | 0.00000 | 100.00% | 98.12% |
| 4 rollouts | 0.01485 | 80.58% | 98.12% |
| Critic | 0.02773 | 56.02% | 98.12% |

Critic minus rollouts gives relative MAE +0.01288 [+0.01127, +0.01423] and ranking accuracy -24.55 [-27.31, -21.80] points.

| Policy | Greedy success | Greedy final Brier | Stochastic mixed Brier | Original view survives | Any site match |
|---|---:|---:|---:|---:|---:|
| Original B0 | 61.71% | 0.28734 | 0.27620 | 5.70% | 66.67% |
| Exact | 59.81% | 0.30692 | 0.29760 | 17.76% | 66.62% |
| 4 rollouts | 60.74% | 0.30180 | 0.29609 | 16.26% | 66.57% |
| Critic | 58.38% | 0.28680 | 0.28454 | 27.00% | 49.12% |
| Critic + KL | 61.76% | 0.29433 | 0.28017 | 8.74% | 66.67% |
| Exact + KL | 61.53% | 0.29617 | 0.28034 | 8.11% | 66.67% |
| Exact, 720 updates | 58.70% | 0.30955 | 0.29712 | 17.08% | 66.34% |
| 4 rollouts, 720 updates | 59.58% | 0.30946 | 0.29889 | 15.60% | 66.44% |

Mean KL from the target update to the fitted actor on B0 development prefixes was 0.00133 nats for the critic and 0.40335 for exact costs.

| First minus second | Success, points [95%] | Greedy Brier [95%] | Mixed Brier [95%] | Survival, points [95%] |
|---|---:|---:|---:|---:|
| Critic + KL − Critic | +3.38 [+1.30, +5.37] | +0.00754 [-0.01145, +0.03035] | -0.00436 [-0.01033, +0.00239] | -18.26 [-23.55, -12.97] |
| Critic + KL − Exact + KL | +0.23 [-1.06, +2.13] | -0.00184 [-0.01562, +0.01041] | -0.00017 [-0.00153, +0.00132] | +0.64 [+0.46, +0.90] |
| Exact + KL − Exact | +1.71 [+0.09, +3.33] | -0.01075 [-0.02610, +0.00392] | -0.01726 [-0.03175, -0.00575] | -9.65 [-12.69, -7.24] |
| 4 rollouts − Exact | +0.93 [-0.46, +2.31] | -0.00512 [-0.01389, +0.00359] | -0.00152 [-0.00219, -0.00064] | -1.49 [-2.00, -0.99] |
| Critic − 4 rollouts | -2.36 [-5.37, +0.65] | -0.01500 [-0.04224, +0.01280] | -0.01155 [-0.02985, +0.00676] | +10.74 [+7.11, +14.14] |
| Critic + KL − Exact, 720 updates | +3.06 [+1.34, +4.49] | -0.01521 [-0.03018, +0.00089] | -0.01695 [-0.02711, -0.00711] | -8.34 [-11.58, -5.73] |
| Critic + KL − 4 rollouts, 720 updates | +2.18 [+0.93, +3.52] | -0.01512 [-0.02965, -0.00463] | -0.01871 [-0.03274, -0.00724] | -6.86 [-10.77, -3.87] |
| Critic − Exact, 720 updates | -0.32 [-2.04, +1.20] | -0.02275 [-0.04448, -0.00102] | -0.01258 [-0.02838, +0.00322] | +9.93 [+5.84, +13.85] |
| Critic − 4 rollouts, 720 updates | -1.20 [-2.96, +0.42] | -0.02266 [-0.04270, -0.00262] | -0.01435 [-0.03180, +0.00236] | +11.40 [+6.88, +15.93] |
| Exact − Original B0 | -1.90 [-4.81, +0.88] | +0.01957 [-0.00232, +0.04347] | +0.02141 [+0.00534, +0.03747] | +12.06 [+9.34, +15.58] |
| 4 rollouts − Original B0 | -0.97 [-3.33, +1.39] | +0.01445 [-0.00690, +0.03339] | +0.01989 [+0.00356, +0.03622] | +10.57 [+7.60, +14.40] |
| Critic − Original B0 | -3.33 [-5.51, -0.79] | -0.00055 [-0.03025, +0.02559] | +0.00834 [+0.00589, +0.01089] | +21.31 [+15.71, +26.90] |
| Critic + KL − Original B0 | +0.05 [-2.96, +2.78] | +0.00699 [-0.02101, +0.02966] | +0.00398 [-0.00070, +0.00996] | +3.05 [+2.67, +3.57] |
| Exact + KL − Original B0 | -0.19 [-2.45, +1.90] | +0.00883 [-0.00788, +0.02819] | +0.00415 [-0.00182, +0.01110] | +2.41 [+2.10, +2.90] |
| Exact, 720 updates − Original B0 | -3.01 [-5.65, -1.02] | +0.02220 [+0.00718, +0.04349] | +0.02092 [+0.00710, +0.03475] | +11.38 [+8.68, +15.08] |
| 4 rollouts, 720 updates − Original B0 | -2.13 [-4.49, -0.42] | +0.02211 [+0.00723, +0.03916] | +0.02269 [+0.00796, +0.03762] | +9.90 [+6.81, +14.27] |

## Switches and appliances

| Cost estimate | Relative MAE | Ranking accuracy | Ranked pairs |
|---|---:|---:|---:|
| Exact | 0.00000 | 100.00% | 97.25% |
| 4 rollouts | 0.00495 | 82.06% | 97.25% |
| Critic | 0.01014 | 53.32% | 97.25% |

Critic minus rollouts gives relative MAE +0.00520 [+0.00433, +0.00617] and ranking accuracy -28.74 [-33.04, -25.08] points.

| Policy | Greedy success | Greedy final Brier | Stochastic mixed Brier | Original view survives | Any site match |
|---|---:|---:|---:|---:|---:|
| Original B0 | 52.13% | 0.24733 | 0.25391 | 6.81% | 36.39% |
| Exact | 52.92% | 0.24775 | 0.25125 | 25.22% | 36.30% |
| 4 rollouts | 52.96% | 0.24563 | 0.25013 | 24.93% | 35.19% |
| Critic | 53.24% | 0.24837 | 0.25211 | 40.08% | 38.61% |
| Critic + KL | 52.78% | 0.24994 | 0.25331 | 8.52% | 40.65% |
| Exact + KL | 52.50% | 0.24768 | 0.25332 | 8.90% | 36.76% |
| Exact, 720 updates | 52.69% | 0.24899 | 0.25186 | 26.39% | 35.37% |
| 4 rollouts, 720 updates | 52.59% | 0.24575 | 0.25015 | 25.54% | 35.00% |

Mean KL from the target update to the fitted actor on B0 development prefixes was 0.00194 nats for the critic and 0.11768 for exact costs.

| First minus second | Success, points [95%] | Greedy Brier [95%] | Mixed Brier [95%] | Survival, points [95%] |
|---|---:|---:|---:|---:|
| Critic + KL − Critic | -0.46 [-1.20, -0.00] | +0.00157 [-0.00168, +0.00483] | +0.00119 [-0.00116, +0.00371] | -31.55 [-36.07, -28.17] |
| Critic + KL − Exact + KL | +0.28 [-0.00, +0.65] | +0.00227 [+0.00055, +0.00443] | -0.00001 [-0.00058, +0.00055] | -0.38 [-0.76, -0.00] |
| Exact + KL − Exact | -0.42 [-0.79, -0.05] | -0.00007 [-0.00263, +0.00202] | +0.00207 [-0.00067, +0.00528] | -16.32 [-19.69, -12.94] |
| 4 rollouts − Exact | +0.05 [+0.00, +0.14] | -0.00212 [-0.00450, -0.00033] | -0.00112 [-0.00233, -0.00028] | -0.28 [-0.72, +0.28] |
| Critic − 4 rollouts | +0.28 [+0.00, +0.65] | +0.00274 [-0.00009, +0.00562] | +0.00198 [+0.00060, +0.00338] | +15.14 [+9.86, +20.68] |
| Critic + KL − Exact, 720 updates | +0.09 [-0.00, +0.28] | +0.00096 [-0.00157, +0.00321] | +0.00145 [-0.00108, +0.00433] | -17.86 [-20.99, -14.73] |
| Critic + KL − 4 rollouts, 720 updates | +0.19 [-0.00, +0.56] | +0.00419 [+0.00014, +0.00722] | +0.00315 [+0.00116, +0.00516] | -17.01 [-20.32, -14.02] |
| Critic − Exact, 720 updates | +0.56 [+0.00, +1.48] | -0.00062 [-0.00368, +0.00268] | +0.00025 [-0.00215, +0.00207] | +13.69 [+8.76, +18.62] |
| Critic − 4 rollouts, 720 updates | +0.65 [+0.00, +1.76] | +0.00262 [+0.00079, +0.00445] | +0.00196 [+0.00093, +0.00299] | +14.54 [+9.20, +20.32] |
| Exact − Original B0 | +0.79 [-0.28, +2.73] | +0.00042 [-0.00514, +0.00587] | -0.00266 [-0.00834, +0.00201] | +18.41 [+15.37, +21.65] |
| 4 rollouts − Original B0 | +0.83 [-0.28, +2.78] | -0.00170 [-0.00706, +0.00431] | -0.00378 [-0.00878, +0.00033] | +18.13 [+15.12, +21.32] |
| Critic − Original B0 | +1.11 [-0.09, +2.96] | +0.00104 [-0.00584, +0.00732] | -0.00180 [-0.00668, +0.00199] | +33.27 [+30.27, +37.44] |
| Critic + KL − Original B0 | +0.65 [-0.56, +2.69] | +0.00261 [-0.00165, +0.00650] | -0.00061 [-0.00315, +0.00136] | +1.72 [+1.23, +2.33] |
| Exact + KL − Original B0 | +0.37 [-0.65, +2.04] | +0.00035 [-0.00297, +0.00312] | -0.00060 [-0.00294, +0.00145] | +2.09 [+1.39, +2.91] |
| Exact, 720 updates − Original B0 | +0.56 [-0.83, +2.69] | +0.00166 [-0.00404, +0.00728] | -0.00205 [-0.00740, +0.00237] | +19.58 [+16.52, +22.69] |
| 4 rollouts, 720 updates − Original B0 | +0.46 [-1.11, +2.69] | -0.00158 [-0.00774, +0.00463] | -0.00376 [-0.00848, -0.00003] | +18.73 [+15.36, +21.81] |
