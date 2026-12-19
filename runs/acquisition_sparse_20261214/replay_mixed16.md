# Independent PushT forecast replay

[Protocol](protocol.md) · [Checks and input hashes](replay_mixed16.json)

All 6 fits passed. Each uses the 96 development histories. Across fits the replay checked 27,432 query clocks and 54,864 horizon losses. Each entry is the largest absolute discrepancy across a fit. The tolerance is 0.00005.

| Arm | Rendering | Seed | +6 | +12 | Full targets | Episode summaries |
|---|---|---:|---:|---:|---:|---:|
| mixed16 | v5b | 17 | 7.53e-07 | 2.01e-06 | 9.17e-07 | 4.06e-07 |
| mixed16 | v5b | 29 | 5.79e-07 | 1.76e-06 | 9.26e-07 | 3.73e-07 |
| mixed16 | v5b | 43 | 5e-07 | 1.72e-06 | 8.74e-07 | 4.48e-07 |
| mixed16 | v5c | 17 | 3.45e-07 | 1.06e-06 | 6.74e-07 | 3.39e-07 |
| mixed16 | v5c | 29 | 4.6e-07 | 9.1e-07 | 1.1e-06 | 5.07e-07 |
| mixed16 | v5c | 43 | 5.08e-07 | 1.03e-06 | 1.12e-06 | 3.18e-07 |

The replay checks family order, causal frame retention, checkpoint references and source hashes before scoring. It reconstructs four recent frames, two stored frames, their incoming actions and ages, and the recorded action plan from the validation inputs. It runs the frozen world model on CPU without candidate tables or sparse scoring code.

At every active clock, the decoded forecast norm, observed target norm and target projection into the forecast basis give the full squared error. The archive also contains full 5,120-dimensional observed targets at 1,152 clocks across fits, the final clock and 20 decisions earlier. Those direct errors were checked against both the projected calculation and the receipt.

The replay independently reproduced every greedy write for 0 local CPU fits. For H200 fits it checks the saved greedy path and its forecast errors. The H200 selector weights are referenced by digest and are not loaded locally. No training, new performance comparison or confirmation evaluation is included.
