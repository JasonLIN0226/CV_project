# Independent PushT forecast replay

[Protocol](protocol.md) · [Checks and input hashes](replay.json)

All 24 fits passed. Each uses the 96 development histories. Across fits the replay checked 109,728 query clocks and 219,456 horizon losses. Each entry is the largest absolute discrepancy across a fit. The tolerance is 0.00005.

| Arm | Rendering | Seed | +6 | +12 | Full targets | Episode summaries |
|---|---|---:|---:|---:|---:|---:|
| mixed16 | v5b | 17 | 7.53e-07 | 2.01e-06 | 9.17e-07 | 4.06e-07 |
| mixed16 | v5b | 29 | 5.79e-07 | 1.76e-06 | 9.26e-07 | 3.73e-07 |
| mixed16 | v5b | 43 | 5e-07 | 1.72e-06 | 8.74e-07 | 4.48e-07 |
| cold16 | v5b | 17 | 7.02e-07 | 1.55e-06 | 9.11e-07 | 3.87e-07 |
| cold16 | v5b | 29 | 5.43e-07 | 1.75e-06 | 1.06e-06 | 3.64e-07 |
| cold16 | v5b | 43 | 5.7e-07 | 1.43e-06 | 8.44e-07 | 3.63e-07 |
| mixed4 | v5b | 17 | 5.99e-07 | 1.73e-06 | 9.58e-07 | 4.3e-07 |
| mixed4 | v5b | 29 | 5.09e-07 | 1.75e-06 | 9.26e-07 | 3.73e-07 |
| mixed4 | v5b | 43 | 6.7e-07 | 1.52e-06 | 1.17e-06 | 4.72e-07 |
| cold4 | v5b | 17 | 2.98e-07 | 9.4e-07 | 1.1e-06 | 3.54e-07 |
| cold4 | v5b | 29 | 2.22e-07 | 1.29e-06 | 1.59e-06 | 6.25e-07 |
| cold4 | v5b | 43 | 2.04e-07 | 1.2e-06 | 7.97e-07 | 3.12e-07 |
| mixed16 | v5c | 17 | 3.45e-07 | 1.06e-06 | 6.74e-07 | 3.39e-07 |
| mixed16 | v5c | 29 | 4.6e-07 | 9.1e-07 | 1.1e-06 | 5.07e-07 |
| mixed16 | v5c | 43 | 5.08e-07 | 1.03e-06 | 1.12e-06 | 3.18e-07 |
| cold16 | v5c | 17 | 4.3e-07 | 9.51e-07 | 9.97e-07 | 3.46e-07 |
| cold16 | v5c | 29 | 3.26e-07 | 8.01e-07 | 8.57e-07 | 3.92e-07 |
| cold16 | v5c | 43 | 5.4e-07 | 7.66e-07 | 1.56e-06 | 3.23e-07 |
| mixed4 | v5c | 17 | 5.42e-07 | 1.12e-06 | 8.31e-07 | 3.22e-07 |
| mixed4 | v5c | 29 | 4.1e-07 | 1.12e-06 | 9.45e-07 | 3.75e-07 |
| mixed4 | v5c | 43 | 4.19e-07 | 8.78e-07 | 1.17e-06 | 3.85e-07 |
| cold4 | v5c | 17 | 2.64e-07 | 8.96e-07 | 9.03e-07 | 4.1e-07 |
| cold4 | v5c | 29 | 1.87e-07 | 7.67e-07 | 8.82e-07 | 4.02e-07 |
| cold4 | v5c | 43 | 1.9e-07 | 9.73e-07 | 1.17e-06 | 4.81e-07 |

The replay checks family order, causal frame retention, checkpoint references and source hashes before scoring. It reconstructs four recent frames, two stored frames, their incoming actions and ages, and the recorded action plan from the validation inputs. It runs the frozen world model on CPU without candidate tables or sparse scoring code.

At every active clock, the decoded forecast norm, observed target norm and target projection into the forecast basis give the full squared error. The archive also contains full 5,120-dimensional observed targets at 4,608 clocks across fits, the final clock and 20 decisions earlier. Those direct errors were checked against both the projected calculation and the receipt.

The replay independently reproduced every greedy write for 6 local CPU fits. For H200 fits it checks the saved greedy path and its forecast errors. The H200 selector weights are referenced by digest and are not loaded locally. No training, new performance comparison or confirmation evaluation is included.
