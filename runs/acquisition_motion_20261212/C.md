# Do selector-generated contexts improve the reader?

**TL;DR** In all nine seed combinations the adapter trained with a mixture of fixed rules (C1) achieved lower terminal visual error than the equally trained adapter using current greedy selector contexts (C2). C2 met the 1% terminal tolerance but failed the early-penalty criterion.

[Design and decision rule](protocol_c.md) · [Training](../../scripts/train_scorer/acquisition_motion_c.py) · [Evaluation](../../scripts/evaluate/acquisition_motion_c.py) · [Results by round and seed](summary_c.json)

The recent predictor stays frozen. All variants start from the same A4 reader and selector for each seed combination. C0 trains the selector alone. C1 and C2 alternate three rounds of reader and selector optimization. C2-reader adapts to the initial frozen A4 selector. Reader exposure to its own current selector occurs only in C2. Physical trajectories and actions are always logged.

## Matched inputs and deployment

Each number is MSE in units of 10⁻³. The first three columns use identical initial A4 histories. The early penalty averages each earlier query's forecast error minus the same reader's masked error within that episode. Native uses the arm's own greedy selector.

| Final checkpoint | Matched early | Matched penalty | Matched terminal | Native terminal | Native position |
|---|---:|---:|---:|---:|---:|
| A4 frozen | 11.799 | +0.018 | 21.858 | 21.858 | 35.998 |
| C0 selector alone | 11.799 | +0.018 | 21.858 | 21.854 | 35.970 |
| C1 fixed-rule mixture | 11.809 | +0.024 | 21.685 | 21.679 | 35.782 |
| C2 current selector | 11.810 | +0.029 | 21.850 | 21.849 | 36.120 |
| C2-reader | 11.810 | +0.029 | 21.852 | 21.852 | 36.141 |

For each paired contrast, we average siblings and all nine seed combinations before bootstrapping 96 development families with 20,000 paired resamples. Intervals condition on these seeds. The comparison of C2 with C1 used exactly the same forecast clocks, order, update counts and model seeds. Both rebuilt the cost table after every adapter update round.

| Final contrast, 10⁻³ | Frozen A4 inputs | Native deployment |
|---|---:|---:|
| C2 − C1 early penalty | +0.0051 [−0.0004, +0.0108] | +0.0064 [+0.0009, +0.0122] |
| C2 − C1 terminal | +0.165 [+0.135, +0.194] | +0.170 [+0.139, +0.202] |
| C2 − 1.01 × C1 terminal | −0.052 [−0.080, −0.025] | −0.047 [−0.075, −0.019] |
| C2 − C1 decoded position | +0.263 [+0.132, +0.413] | +0.338 [+0.167, +0.544] |
| C1 − C0 terminal | −0.173 [−0.247, −0.099] | −0.174 [−0.249, −0.100] |
| C2 − C0 terminal | −0.008 [−0.087, +0.070] | −0.004 [−0.083, +0.073] |
| C2 − C2-reader terminal | −0.002 [−0.005, +0.001] | −0.003 [−0.018, +0.013] |
| C0 − A4 terminal | 0 by construction | −0.004 [−0.014, +0.007] |

C1's benefit persists on the same A4 memories and is already present after its first adapter update. This points to the adapter fit. By construction C2 reuses a narrower set of histories within an update round. C1 varies the generating rule on each training query. Differences in coverage and sampling frequency are both possible mechanisms. This comparison cannot separate them. The small shift in early penalty also needs context. Early matched raw error is effectively unchanged between C2 and C1, with a 95% interval of [−0.008, +0.009] in units of 10⁻³. A lower masked error in C2 accounts for most of the numerical increase in the penalty.

## Context controls

| Reader | Empty slots | Random | FIFO | A4 | Oracle pair | Other sibling at same times |
|---|---:|---:|---:|---:|---:|---:|
| A4 and C0 | 22.117 | 22.185 | 22.096 | 21.858 | 22.595 | 22.708 |
| C1 | 21.950 | 21.970 | 21.916 | 21.685 | 22.294 | 22.408 |
| C2 | 22.089 | 22.194 | 22.114 | 21.850 | 22.536 | 22.679 |
| C2-reader | 22.095 | 22.200 | 22.118 | 21.852 | 22.552 | 22.691 |

Rows use the final reader and fixed input policies. Values are terminal raw MSE ×10⁻³. The oracle pair scores better numerically than a visually matched but incorrect pair, yet worse than masking. For 26 earlier queries in 11 families with short-range evidence, **zero** have two older visible observations from the same motion segment outside the recent window. The oracle-minus-empty comparison at these low-history clocks is unavailable. General early clocks include history-dependent cases and cannot stand in for this control.

## Cost and checks

Each of C0–C2 used 120 additional selector updates per seed pair. C1, C2 and C2-reader each used 360 adapter updates and 23,040 training examples per seed pair. C1 and C2 each made 189,954 additional terminal pair predictions from 768 cached base calls per seed pair. C0 reused A4's table. No new simulator interaction or teacher fitting occurred. Parameter counts, slot bytes and deployment path are identical to [Motion A](README.md).

A preflight test (26367769) caught an update of padded history after episode termination, corrected before fitting. The rerun (26367934) passed three checks. Fitting took 103 s on one RTX6000 (26368192), evaluation 70 s on CPU (26368194). Evaluation scored 7,449,390 adapter outputs using 479,466 recent predictions, including all rounds and the fixed reference. Round logs and per-episode arrays are the c_r*_s* files in this directory.

## Supplemental deployment audit

A separate [audit](../../scripts/evaluate/acquisition_motion_c_audit.py) recomputed terminal pair costs from the final weights and checked greedy, fixed, FIFO, random and diagnostic cue outcomes against the original episode records. All checks passed. C1 retains the lowest raw error under the exact stochastic expectation. All values use units of 10⁻³.

| Arm | Stochastic raw | Stochastic position | Native raw − A0, 95% interval |
|---|---:|---:|---:|
| A4 | 21.861 | 35.948 | +0.208 [−0.308, +0.710] |
| C0 | 21.859 | 35.974 | +0.203 [−0.301, +0.705] |
| C1 | 21.684 | 35.821 | +0.029 [−0.485, +0.544] |
| C2 | 21.851 | 36.126 | +0.199 [−0.321, +0.721] |
| C2-reader | 21.859 | 36.089 | +0.202 [−0.315, +0.718] |

C1's advantage over C0 and C2 still leaves its gain against recent-only A0 unresolved. Its native decoded position error exceeds A0's by 0.765 [0.119, 1.443]. C1 benefits when the correct annotated pair replaces the other sibling's pair at matched times (raw difference −0.114 [−0.221, −0.008]), yet its annotated inputs still give higher error than masking (+0.345 [0.201, 0.487]). This is a concrete distinction between sensitivity to the right content and achieving better predictions by supplying that content.

[Per-seed checks and paired diagnostics](c_audit.json) use the same family resampling scheme with a separate bootstrap seed. Small interval-endpoint differences from the A report reflect independent resampling. Job 26369543 reached the eight-minute limit before completing and produced no aggregate. The automatic retry 26370041 completed in 497 s with 2,170,710 adapter calls and 9,216 recent predictions.
