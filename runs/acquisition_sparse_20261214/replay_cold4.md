# Independent PushT forecast replay

[Protocol](protocol.md) · [Checks and input hashes](replay_cold4.json)

All 6 fits passed. Each uses the 96 development histories. Across fits the replay checked 27,432 query clocks and 54,864 horizon losses. Each entry is the largest absolute discrepancy across a fit. The tolerance is 0.00005.

| Arm | Rendering | Seed | +6 | +12 | Full targets | Episode summaries |
|---|---|---:|---:|---:|---:|---:|
| cold4 | v5b | 17 | 2.98e-07 | 9.4e-07 | 1.1e-06 | 3.54e-07 |
| cold4 | v5b | 29 | 2.22e-07 | 1.29e-06 | 1.59e-06 | 6.25e-07 |
| cold4 | v5b | 43 | 2.04e-07 | 1.2e-06 | 7.97e-07 | 3.12e-07 |
| cold4 | v5c | 17 | 2.64e-07 | 8.96e-07 | 9.03e-07 | 4.1e-07 |
| cold4 | v5c | 29 | 1.87e-07 | 7.67e-07 | 8.82e-07 | 4.02e-07 |
| cold4 | v5c | 43 | 1.9e-07 | 9.73e-07 | 1.17e-06 | 4.81e-07 |

The replay checks family order, causal frame retention, checkpoint references and source hashes before scoring. It reconstructs four recent frames, two stored frames, their incoming actions and ages, and the recorded action plan from the validation inputs. It runs the frozen world model on CPU without candidate tables or sparse scoring code.

At every active clock, the decoded forecast norm, observed target norm and target projection into the forecast basis give the full squared error. The archive also contains full 5,120-dimensional observed targets at 1,152 clocks across fits, the final clock and 20 decisions earlier. Those direct errors were checked against both the projected calculation and the receipt.

The replay independently reproduced every greedy write for 6 local CPU fits. For H200 fits it checks the saved greedy path and its forecast errors. The H200 selector weights are referenced by digest and are not loaded locally. No training, new performance comparison or confirmation evaluation is included.
