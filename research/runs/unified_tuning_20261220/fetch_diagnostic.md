# Which puck pairs survive?

This descriptive analysis uses the locked policies on the same 64 fixtures. Each percentage is over all inventories, including those missing a role. A retained pair is viable if the robot would have succeeded by loading those two pucks. The frozen planner can choose any of the 64 loads. We verified its chosen load on every record.

| Measure | Default | Tuned | Fitted values | Imitation | Tuned minus default [95% CI] |
|---|---:|---:|---:|---:|---:|
| One of each role | 70.97 | 97.53 | 97.88 | 99.10 | +26.56 [+25.68, +27.43] |
| Retained pair would succeed | 39.67 | 43.60 | 72.90 | 44.30 | +3.93 [+3.17, +4.76] |
| Planner loaded the retained pair | 59.43 | 73.99 | 89.38 | 63.90 | +14.56 [+13.98, +15.16] |
| Tied maximum | 40.57 | 26.01 | 10.62 | 36.10 | -14.56 [-15.16, -13.98] |
| Actual success | 42.95 | 45.26 | 73.73 | 47.92 | +2.31 [+1.43, +3.24] |
| Failure, one role missing | 26.47 | 2.41 | 1.94 | 0.84 | -24.06 [-24.95, -23.19] |
| Failure, retained pair would fail | 30.16 | 51.21 | 24.27 | 50.26 | +21.05 [+19.88, +22.21] |
| Failure, retained pair would succeed | 0.42 | 1.12 | 0.06 | 0.99 | +0.70 [+0.35, +1.09] |

The last three rows partition all failures. They describe observed behavior. Changing a retained record can also change the command, so these groups cannot identify causal effects. Imitation starts from random weights. Intervals resample paired fixtures with the training seeds fixed.
