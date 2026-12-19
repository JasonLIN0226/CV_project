# PushT distractors with frozen A6

**Interim readout.** All three prespecified seed pairs for the original distractor development split completed the PaFu-KV fits. The clean rendering and matched full-prefix imitation fits were still incomplete at this readout. [Design](protocol.md) · [B2b](../acquisition_crossover_20261212/results.md) · [PaFu-KV seed 17](v5c/pafu_17.json) · [29](v5c/pafu_29.json) · [43](v5c/pafu_43.json)

The terminal-supervised selector followed by mixed observed-future DP improves final forecasts against both PaFu-KV adaptations. Its mean earlier error increases slightly, leaving a smaller gain on the combined objective. The mixed-error intervals against continued supervision include zero. One continued supervised selector has a lower average mixed error.

| Trained policy | Final | Earlier | Mixed | DP reference − policy, mixed [95%] |
|---|---:|---:|---:|---:|
| Terminal start → mixed DP reference | 0.47972 | 0.83274 | 0.65623 | — |
| PaFu-KV write-once | 0.50258 | 0.82795 | 0.66527 | −0.00904 [−0.01773, −0.00008] |
| PaFu-KV project rescoring | 0.50436 | 0.82975 | 0.66705 | −0.01083 [−0.01944, −0.00201] |
| Terminal supervised start | 0.49488 | 0.83535 | 0.66512 | −0.00889 [−0.01739, −0.00075] |
| Mixed supervised start | 0.48619 | 0.82733 | 0.65676 | −0.00053 [−0.00861, +0.00750] |
| Terminal start → terminal CE | 0.48492 | 0.83435 | 0.65964 | −0.00341 [−0.01164, +0.00412] |
| Terminal start → mixed CE | 0.49700 | 0.82903 | 0.66302 | −0.00679 [−0.01440, +0.00099] |
| Mixed start → terminal CE | 0.47574 | 0.82996 | 0.65285 | +0.00338 [−0.00357, +0.01057] |
| Mixed start → mixed CE | 0.48889 | 0.82576 | 0.65733 | −0.00110 [−0.00784, +0.00519] |

The paired final-error changes are −0.02287 [−0.03957, −0.00582] against write-once and −0.02464 [−0.04211, −0.00657] against rescoring. Earlier errors change by +0.00479 [−0.00207, +0.01192] and +0.00299 [−0.00296, +0.00928], respectively.

| Mixed error difference | 17 / 113 | 29 / 127 | 43 / 149 |
|---|---:|---:|---:|
| Reference − write-once | −0.02101 | −0.01008 | +0.00398 |
| Reference − rescoring | −0.02157 | −0.01379 | +0.00289 |
| Reference − same-start mixed CE | −0.00680 | −0.01693 | +0.00337 |

The third seed pair reverses all three differences. The 20,000 paired bootstrap draws resample 32 families, averaging siblings and seeds within each family. These exploratory intervals condition on the fitted seeds. Every method receives the same two history slots, four recent frames and frozen world model for forecasting. The [PaFu-KV adaptations](README.md) use different input features and fitting budgets. The terminal-start mixed CE control shares the reference initialization, feedback schedule and additional selector linear compute. These results concern logged forecast errors, with no direct measure of action quality.
