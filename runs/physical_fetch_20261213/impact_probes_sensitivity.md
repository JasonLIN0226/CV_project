# Which measurement carries the mass signal?

Exploratory follow-up after seeing the [primary identification diagnostic](impact_probes_report.md). Motion at full simulator precision had a 10.74-point advantage over motion rounded to 1 mm for the same eight probes. Is the dependence on resolution confined to the puck, the gripper or both?

Reuse that exact diagnostic and initial eight probes only. Verify that the frozen outcome model reproduces the archived private forecasts and unchanged motion baselines. Fit separate inverse models with the original recipe under six prespecified changes to the input displacement streams.

1. Keep puck x only.
2. Keep gripper x only.
3. Round both displacement streams to 0.1 mm.
4. Round both to 0.5 mm.
5. Round the puck to 1 mm and leave the gripper at full precision.
6. Round the gripper to 1 mm and leave the puck at full precision.

Mask a channel with zero before feature construction, keeping the same input dimension. Rounding precedes derivatives. The effect includes retraining the inverse model. Report physical parameter recovery, task success, paired differences from the original recent and full-precision motion scores and changes after privately correcting only masses. These are post hoc sensitivity checks on reused development data. They do not establish real sensor noise tolerance or select a new primary observation. No E3 decision.
