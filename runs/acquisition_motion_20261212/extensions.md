# Attention and joint fine-tuning on Motion

**TL;DR** Both tested extensions increase visual error relative to the original A4 residual reader. Keeping the temporal predictor frozen performs better under matched extra optimization.

[Development design](protocol_extensions.md) · [Fit code](../../scripts/train_scorer/acquisition_motion_extensions.py) · [Scoring](../../scripts/evaluate/acquisition_motion_extensions.py) · [Per-seed results](extensions_summary.json) · [Per-episode outcomes](extensions_outcomes.npz)

These are exploratory follow-ups on the same 96 previously used development families and the same reader and selector seeds as [Motion A](README.md). All rows use two slots. Metrics average +3 and +6. MSE values are multiplied by 10³. The matched column uses histories from the original frozen A4 selector. Native and stochastic refer to the final policy's greedy deployment and exact stochastic expectation.

| System | Matched raw | Native raw | Stochastic raw | Native position | Cue pair |
|---|---:|---:|---:|---:|---:|
| A4 residual | 21.858 | 21.858 | 21.861 | 35.998 | 6.25% |
| A5 cross-attention | 25.146 | 24.627 | 24.634 | 35.973 | 2.72% |
| Extra selector | 21.858 | 21.852 | 21.858 | 35.996 | 6.31% |
| Extra adapter + selector | 21.835 | 21.827 | 21.835 | 36.192 | 6.77% |
| A7 temporal MLP + adapter + selector | 22.155 | 22.148 | 22.154 | 36.785 | 6.94% |

## Which component changed?

A5 reads the past through four-head cross-attention. A frozen copy of the A0 hidden layers provides the horizon queries. The adapter and its own always-empty control start with identical parameters and use paired clocks and updates. A5 trains its own selector using the same schedule as A4. The attention adapter has 214,784 trainable parameters, or 416,512 including the copied frozen hidden layers. The A4 residual adapter has 245,216. The result applies to the two implemented architectures, whose parameter counts differ. A5 and the extra-update arms ran on an RTX6000. The original A4 fit used an L40S. All scores were recomputed together on CPU.

The three extra-update rows start from the same frozen A4 checkpoint for each reader and selector seed. They share 120 additional steps and two synchronized batches of 64 trajectories each. The selector gradient is the full dynamic programming derivative of expected terminal risk on selector-fit families. It treats the forecast table as fixed for that update. Reader gradients average every terminal memory forecast over detached policy probabilities on disjoint reader-fit families. Both gradients use the same parameter snapshot. Each control computes both gradients and discards those for the frozen parameters. A7 updates the recent temporal MLP together with the adapter and selector. I-JEPA and both PCA maps stay frozen throughout.

| Paired difference, 10⁻³ | Matched raw | Native raw | Native position |
|---|---:|---:|---:|
| A5 − A4 | +3.288 [+2.228, +4.354] | +2.770 [+1.724, +3.829] | −0.026 [−0.842, +0.773] |
| Extra selector − A4 | 0 | −0.006 [−0.016, +0.004] | −0.002 [−0.051, +0.048] |
| Extra adapter + selector − extra selector | −0.023 [−0.069, +0.021] | −0.025 [−0.073, +0.021] | +0.196 [+0.002, +0.416] |
| A7 − extra selector | +0.297 [+0.236, +0.358] | +0.297 [+0.236, +0.359] | +0.789 [+0.494, +1.116] |
| A7 − extra adapter + selector | +0.320 [+0.286, +0.356] | +0.322 [+0.287, +0.358] | +0.593 [+0.440, +0.759] |

Intervals use 20,000 paired family bootstrap draws after averaging siblings and fixed seeds. As in A, the intervals do not adjust for exploration of multiple contrasts.

A5 does learn a useful selection rule relative to its own controls. Native raw differences were −0.380 [−0.566, −0.208] against the matched A5-empty, −0.591 [−0.756, −0.442] against the same reader masked, −0.573 [−0.748, −0.414] against FIFO, −0.584 [−0.737, −0.446] against uniform and −0.528 [−0.711, −0.368] against an age-matched content swap, all in 10⁻³ units. Nevertheless, A5-empty already has raw error 25.008, well above the A4 empty-control value 22.073. The attention architecture's weakness in this run appears even before evaluating informative histories. Unfreezing the recent MLP also hurts on matched histories. These findings support retaining the simpler frozen temporal predictor for this development setting.

## Resources

- A5 training, per reader, used 92,160 examples per adapter, 63,318 terminal pair evaluations for its selector table and 200 updates per selector. Each matched extra-update arm used 1,882,800 reader-side and 1,899,540 selector-side pair forecasts and 15,360 recent predictions for each of nine seed pairs. No teacher or simulator calls.
- Each slot occupies 528 bytes. Single-example CPU reader latency including reconstruction ranged from 0.325 to 0.354 ms for A5 and 0.212 to 0.213 ms for A7. The selector took 2.90 to 3.18 ms over 20 overflows. These times omit I-JEPA encoding.
- Three tests passed in Torch job 26368612. Training 26368740 took 189 s. Scoring 26368741 took 113 s and evaluated 2,174,166 adapter forecasts plus 8,640 recent forecasts excluding timing calls. Fit details are available for [reader 17](extensions_17.json), [29](extensions_29.json) and [43](extensions_43.json).
