# Matched adapter updates with a frozen two-slot selector

[Protocol](protocol.md) · [Threshold tests and per-seed losses](paired.json)

All results reuse the original development split. Each interval resamples 32 families 20,000 times while keeping the three siblings and three seed pairs together. Lower MSE is better. C0 is the unchanged adapter. Fixed uses two FIFO or reservoir slots, sampled follows the stochastic selector and greedy follows its deployment choices. Only the adapter changes. The final query precedes the push. The earlier query is twenty frames before that.

## v5c

| Adapter | Final MSE | Earlier MSE | Final loss minus sibling swap | Earlier loss minus sibling swap |
|---|---:|---:|---:|---:|
| A0 | 0.56149 | 0.74924 | — | — |
| A-empty | 0.56339 | 0.76161 | — | — |
| C0 | 0.49625 | 0.82249 | -0.28083 [-0.32803, -0.23641] | +0.00086 [-0.00110, +0.00289] |
| fixed | 0.51168 | 0.70471 | -0.18258 [-0.21578, -0.15157] | +0.00006 [-0.00094, +0.00107] |
| sampled | 0.45517 | 0.70098 | -0.44832 [-0.53418, -0.36833] | -0.00053 [-0.00154, +0.00043] |
| greedy | 0.45517 | 0.70105 | -0.44848 [-0.53430, -0.36845] | -0.00054 [-0.00155, +0.00043] |

| Paired loss difference | Final [95%] | Earlier [95%] |
|---|---:|---:|
| greedy-C0 | -0.04109 [-0.06435, -0.01842] | -0.12145 [-0.13864, -0.10351] |
| fixed-C0 | +0.01542 [+0.00071, +0.02974] | -0.11779 [-0.13324, -0.10176] |
| greedy-fixed | -0.05651 [-0.07982, -0.03341] | -0.00366 [-0.01130, +0.00416] |
| sampled-fixed | -0.05651 [-0.07979, -0.03335] | -0.00373 [-0.01135, +0.00408] |
| greedy-A0 | -0.10632 [-0.14719, -0.06652] | -0.04820 [-0.06837, -0.02765] |
| greedy-A-empty | -0.10823 [-0.14854, -0.06886] | -0.06056 [-0.08122, -0.03993] |
| greedy-greedy_masked | -0.20835 [-0.26076, -0.15824] | -0.00839 [-0.01961, +0.00297] |
| greedy-greedy_fifo | -0.23524 [-0.28904, -0.18399] | -0.00998 [-0.02098, +0.00113] |
| greedy-greedy_random | -0.22015 [-0.28219, -0.15987] | -0.01316 [-0.02282, -0.00338] |

Earlier preservation with terminal benefit passed: **True**. Additional credit for selecting the training histories passed: **False**.

## v5b

| Adapter | Final MSE | Earlier MSE | Final loss minus sibling swap | Earlier loss minus sibling swap |
|---|---:|---:|---:|---:|
| A0 | 0.61547 | 0.76917 | — | — |
| A-empty | 0.61551 | 0.79379 | — | — |
| C0 | 0.53086 | 0.88717 | -0.28148 [-0.33535, -0.22955] | +0.00652 [-0.00417, +0.01889] |
| fixed | 0.66945 | 0.46173 | -0.17396 [-0.21203, -0.13740] | +0.00511 [-0.00073, +0.01151] |
| sampled | 0.60177 | 0.46860 | -0.31560 [-0.36731, -0.26635] | +0.00399 [-0.00296, +0.01196] |
| greedy | 0.60177 | 0.46854 | -0.31601 [-0.36780, -0.26669] | +0.00399 [-0.00301, +0.01206] |

| Paired loss difference | Final [95%] | Earlier [95%] |
|---|---:|---:|
| greedy-C0 | +0.07092 [+0.03015, +0.11598] | -0.41863 [-0.49843, -0.34610] |
| fixed-C0 | +0.13859 [+0.09094, +0.19338] | -0.42544 [-0.50130, -0.35551] |
| greedy-fixed | -0.06768 [-0.08888, -0.04820] | +0.00681 [-0.00932, +0.02279] |
| sampled-fixed | -0.06768 [-0.08870, -0.04836] | +0.00688 [-0.00915, +0.02276] |
| greedy-A0 | -0.01369 [-0.06368, +0.03939] | -0.30063 [-0.37100, -0.23748] |
| greedy-A-empty | -0.01374 [-0.06280, +0.03873] | -0.32525 [-0.39460, -0.26303] |
| greedy-greedy_masked | -0.08461 [-0.13176, -0.03521] | -0.07481 [-0.11361, -0.03869] |
| greedy-greedy_fifo | -0.11760 [-0.16119, -0.07169] | -0.01998 [-0.04820, +0.00754] |
| greedy-greedy_random | -0.11559 [-0.16493, -0.06572] | -0.02429 [-0.05639, +0.00543] |

Earlier preservation with terminal benefit passed: **False**. Additional credit for selecting the training histories passed: **False**.

