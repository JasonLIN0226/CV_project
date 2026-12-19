# Motion v2 literature baselines

[Open the results panel](../pusht_baselines_20261204/panel.html#motion-v2)

Prediction error is the mean squared error of decoded ball position. Each interval contains 96 validation scene pairs (192 episodes). Every policy is scored by the same three frozen predictors (17, 29, 43) and decoder. Both horizons are in frames after the query. Lower is better.

| Policy | Memory at selection | Ordinary +3 | Ordinary +6 | Long gap +3 | Long gap +6 |
|---|---|---:|---:|---:|---:|
| WEAVER-style sparse memory, stride 5 | two older frames | 0.021176 | 0.024943 | 0.042159 | 0.044345 |
| PaFu-KV, write-once | two older frames | 0.009374 | 0.011395 | 0.027428 | 0.032381 |
| PaFu-KV, project rescoring variant | two older frames | 0.009789 | 0.012027 | 0.029001 | 0.033802 |
| Compress to Remember, recurrent | two learned slots | 0.021221 | 0.024728 | 0.042242 | 0.044563 |
| FrameMorrow, DINOv2, online | two older frames | 0.024205 | 0.027837 | 0.042388 | 0.044642 |
| FrameMorrow, I-JEPA, online | two older frames | 0.024301 | 0.027911 | 0.042066 | 0.044271 |
| Compress to Remember, full history | full history | 0.022322 | 0.026798 | 0.050083 | 0.055704 |
| FrameMorrow, DINOv2, full history | full history | 0.015888 | 0.018618 | 0.033061 | 0.037272 |
| FrameMorrow, I-JEPA, full history | full history | 0.020716 | 0.024554 | 0.041604 | 0.044790 |
| Compress to Remember, full-history teacher | teacher full history | 0.005975 | 0.006772 | 0.016152 | 0.019368 |
| PaFu-KV, attention teacher | privileged future | 0.009318 | 0.011440 | 0.026249 | 0.030980 |
| FrameMorrow, DINOv2 teacher | privileged future | 0.014877 | 0.017976 | 0.040215 | 0.045076 |
| FrameMorrow, I-JEPA teacher | privileged future | 0.017450 | 0.021113 | 0.040327 | 0.043952 |
| Attention | two older frames | 0.009147 | 0.011148 | 0.025911 | 0.030220 |
| Our deletion-cost student | two older frames | 0.021401 | 0.025305 | 0.041540 | 0.044138 |
| FIFO | two older frames | 0.023793 | 0.027355 | 0.042148 | 0.044306 |
| Two visible post-kick frames | privileged cue | 0.006052 | 0.006860 | 0.017639 | 0.021815 |
| Best pair in hindsight | privileged future | 0.002535 | 0.003139 | 0.004508 | 0.005062 |

## What the comparisons show

- On the ordinary gap, PaFu-KV, write-once has the lowest +3 error among the measured two-slot literature policies (0.009374). Project attention scores 0.009147 and our student 0.021401. The paired difference from attention is +0.000227 (95% interval [-0.001138, +0.001690]).
- On the ordinary gap, WEAVER retained two visible post-kick frames in 0/192 episodes.
- On the long gap, PaFu-KV, write-once has the lowest +3 error among the measured two-slot literature policies (0.027428). Project attention scores 0.025911 and our student 0.041540. The paired difference from attention is +0.001517 (95% interval [-0.001070, +0.004082]).
- On the long gap, WEAVER retained two visible post-kick frames in 0/192 episodes.

Intervals use the study’s 2,000 bootstrap resamples of whole scene pairs. Siblings, fitted selectors and readers are averaged within each pair. Intervals are pointwise and conditional on the fitted seeds. [Per-reader values and paired intervals](summary.json)

## Implementation and provenance

- WEAVER keeps the two most recent eligible frame indices divisible by five, with the global frame clock starting at zero. All selectors share the four recent frames. The published WEAVER model uses six sparse memory frames. This row tests its sampling rule at the project’s two-slot budget. [WEAVER, Table 2](https://arxiv.org/html/2606.13672v2)
- PaFu-KV assigns each frame a score when it enters memory. The project rescoring variant updates candidate scores at eviction. Compress to Remember either maintains two learned slots online or compresses full history at the query. FrameMorrow uses DINOv2 or the project’s I-JEPA features to select frames. Its full-history variant uses the planned actions, and its online variant uses executed actions. Each teacher row uses future observations. [Motion evaluator](../../scripts/train_baselines/motion_v2.py)
- The learned selectors use the 1,024 ordinary training episodes at seeds 17, 29 and 43. Each fit is scored under all three original readers. WEAVER has one deterministic selection per episode. The existing project controls come from the registered raw losses for job 17925. Compress to Remember trained for 3,000 updates. Each of the 12 FrameMorrow fits trained for ten epochs and selected a checkpoint on held-out training pairs. [Torch fits and raw episode losses](torch/)
- The Torch preparation job verified the 1,479-member archive and all registered assets. [Torch checksum receipt](torch_archive.json)
- The GPU fits used FP32 with TF32 disabled. The November recipe enables PyTorch deterministic algorithms in warning mode. PyTorch reported nondeterministic attention backward kernels during the compressor and FrameMorrow fits. The table uses the measured Torch losses.
- The full-history compressor teacher reads every eligible frame and the shared action plan. Its score measures the forecast that the two-slot compressor was trained to match.
- For the ordinary interval, 7 methods or teacher rows also have a November Burst result. The largest absolute Torch–Burst difference across both reported horizons is 0.002554 for Compress to Remember, full history at +6. [November measurements](burst_motion.json)
- For the long gap interval, 7 methods or teacher rows also have a November Burst result. The largest absolute Torch–Burst difference across both reported horizons is 0.000420 for Compress to Remember, recurrent at +6. [November measurements](burst_motion.json)

All 24 Motion fits and both training-free evaluations completed on Torch. [Slurm accounting](slurm_accounting.json) · [Torch sha256sum output](torch_sha256sum.txt)

The manifest task prefix `motion_v2.literature` stages the archive, encodes DINOv2, runs the selectors and regenerates this table. [Reproduction manifest](../../configs/reproduction.yaml)
