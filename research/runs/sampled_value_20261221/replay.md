# Deployment replay on modified FetchSlide

All six saved actors reproduced every retained pair, command, role indicator and outcome on 8,192 inventories per fit. Each replay started with the recorded probe stream and used the frozen planner. The same archived outcomes are reused.

| Actor | Seed 17 | Seed 29 | Seed 43 | Mean success (%) |
|---|---:|---:|---:|---:|
| backward | 71.15 | 67.93 | 65.75 | 68.28 |
| kernel | 72.61 | 73.05 | 72.39 | 72.68 |

Kernel minus backward gives +4.40 percentage points [+3.37, +5.41]. This pointwise 95% interval resamples 64 setups jointly 20,000 times, conditional on the fitted actors and previous model selection.
