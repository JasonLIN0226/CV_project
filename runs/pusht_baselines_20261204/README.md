# PushT retention baselines

Each method predicts the same 96 validation episodes from 32 scene families with frozen predictor seeds 17, 29 and 43. v5c includes distractor dots. v5b uses the same marker without distractors. Each dataset provides 2,880 training episodes. At the query, the frozen predictor always receives the four recent frames and the same known action plan.

MSE is the mean squared error at query +12 over 5,120 standardized I-JEPA features. Lower is better. Sibling ID is the fraction of predictions closest to the correct sibling's target (chance 1/3). Marker hit is the fraction of memories containing a marker frame. A dash indicates that the metric is unavailable or has no frame-level interpretation. Each number is the mean of three seeds.

On v5c, **PaFu-KV, write-once** has the lowest online baseline +12 MSE. Its paired difference from the deletion-cost scorer is **-0.0147** (baseline minus scorer, 95% interval [-0.0298, +0.0003]). We average each family's three siblings and three fixed predictor seeds before drawing 50,000 bootstrap samples of the 32 families. This pointwise, unadjusted interval covers the named comparison at the three fixed seeds. The ranking uses these same validation families.

## Online policies

| Method | v5c MSE | v5c sibling ID | v5c marker hit | v5b MSE | v5b sibling ID | v5b marker hit |
|---|---:|---:|---:|---:|---:|---:|
| Recent four frames | 0.7432 | 0.333 | 0.0% | 0.8098 | 0.333 | 0.0% |
| FIFO | 0.7431 | 0.333 | 0.0% | 0.8103 | 0.333 | 0.0% |
| Keep the first frame (one slot) | 0.7447 | 0.333 | — | 0.8099 | 0.333 | — |
| Keep the first two frames | 0.7445 | 0.333 | 0.0% | 0.8106 | 0.333 | 0.0% |
| Random deletion | 0.7452 | 0.333 | 0.0% | 0.8102 | 0.337 | 0.0% |
| Temporal buckets | 0.7443 | 0.333 | 0.0% | 0.8102 | 0.333 | 0.0% |
| Reservoir | 0.7023 | 0.403 | 12.8% | 0.7638 | 0.406 | 12.8% |
| Visual diversity | 0.6183 | 0.573 | 43.8% | 0.4975 | 0.892 | 99.0% |
| Prediction surprise | 0.7082 | 0.375 | 9.7% | 0.7536 | 0.469 | 25.0% |
| Auxiliary reader attention | 0.5164 | 0.778 | 83.7% | 0.5443 | 0.802 | 78.1% |
| WEAVER-style sparse memory, stride 5 | 0.7432 | 0.333 | 0.0% | 0.8105 | 0.333 | 0.0% |
| PaFu-KV, write-once | 0.4587 | 0.875 | 99.7% | 0.5034 | 0.892 | 100.0% |
| PaFu-KV, project rescoring variant | 0.4719 | 0.865 | 97.2% | 0.5010 | 0.896 | 99.3% |
| Compress to Remember, recurrent two slots | 0.7443 | 0.333 | — | 0.8118 | 0.333 | — |
| FrameMorrow, I-JEPA, two slots | 0.7435 | 0.333 | 0.0% | 0.8103 | 0.333 | 0.0% |
| FrameMorrow, DINOv2, two slots | 0.7441 | 0.333 | 0.0% | 0.8103 | 0.333 | 0.0% |
| L2M-style output imitation, matched selector | 0.4618 | 0.861 | 97.9% | 0.4910 | 0.899 | 99.7% |
| Deletion-cost scorer | 0.4734 | 0.872 | 99.7% | 0.5011 | 0.899 | 100.0% |

## Policy variants with access to the full history

| Method | v5c MSE | v5c sibling ID | v5c marker hit | v5b MSE | v5b sibling ID | v5b marker hit |
|---|---:|---:|---:|---:|---:|---:|
| Uniform pair sampled at the query | 0.7212 | 0.382 | — | 0.7865 | 0.392 | — |
| Compress to Remember, full history | 0.7443 | 0.333 | — | 0.8105 | 0.333 | — |
| FrameMorrow, I-JEPA, full history | 0.7436 | 0.333 | 0.0% | 0.8105 | 0.333 | 0.0% |
| FrameMorrow, DINOv2, full history | 0.7413 | 0.337 | 0.3% | 0.8104 | 0.333 | 0.0% |

## Reference and teacher policies

| Method | v5c MSE | v5c sibling ID | v5c marker hit | v5b MSE | v5b sibling ID | v5b marker hit |
|---|---:|---:|---:|---:|---:|---:|
| First and last marker frames (privileged) | 0.4736 | 0.861 | 100.0% | 0.4990 | 0.896 | 100.0% |
| Exhaustive best pair (+12 target available) | 0.3537 | 0.955 | 88.2% | 0.4092 | 0.938 | 88.2% |
| Compress to Remember teacher, frozen reader on all slots | 0.4876 | 0.861 | — | 0.5358 | 0.889 | — |
| PaFu-KV attention teacher (+6 observations available) | 0.4843 | 0.851 | 95.5% | 0.5054 | 0.885 | 98.6% |
| FrameMorrow I-JEPA teacher (+12 observations available) | 0.7435 | 0.333 | 0.0% | 0.8105 | 0.333 | 0.0% |
| FrameMorrow DINOv2 teacher (+12 observations available) | 0.7436 | 0.333 | 0.0% | 0.8105 | 0.337 | 0.0% |

## Method details

- WEAVER-style sparse memory keeps the last two frames divisible by five as they leave the recent window. Both PushT settings use four recent frames and the original predictor. The published model uses six sparse frames. [WEAVER, Table 2](https://arxiv.org/html/2606.13672v2)
- The frozen predictor pools slots by their mean and maximum. PaFu-KV uses an auxiliary attention reader trained on the PushT training split. That reader supplies supervision to the write-once and rescoring students. Each deployed student selects frames using past inputs, and the original frozen predictor scores those frames. Auxiliary reader attention uses its weights directly during online selection. The privileged PaFu-KV teacher also sees six observations after the query.
- Compress to Remember distils the same frozen predictor evaluated with every eligible frame. The recurrent version maintains two synthetic items throughout an episode. The full-history version compresses at the query. The teacher uses more slots than the two seen in predictor training.
- L2M-style output imitation trains the same deletion scorer, with each candidate pair scored against the frozen reader’s full-history forecast. Both arms are evaluated against the observed future. [Paired Motion and PushT results](../matched_targets_20261210/README.md)
- FrameMorrow uses its causal selector and future-similarity target. The full-history variant ranks all eligible frames at the query using the planned actions. The online variant scores three candidates at each eviction using executed actions. DINOv2 uses the frozen ViT-B/14 class token. The I-JEPA variant uses the project features. Each selector trains for ten epochs and takes its best checkpoint on a 10% holdout of training families. Both encoders pass the selected frames through the same PushT predictor.
- Prediction surprise scores the error of an earlier +6 forecast after the observation arrives. The forecast extends the last observed action. Keep-first retains frames 0 and 1.
- The exhaustive best pair uses the realized target for frame selection. The marker reference uses the labeled marker times. Both are privileged references.

On v5c predictor seed 17, the reader mapped both learned compressor slot pairs to near-zero embeddings. Replacing one synthetic slot with a real marker frame lowered the full-history compressor's +12 MSE from 0.7483 to 0.4842. [Measured checkpoint audit](v5c_pacc_seed17_check.json) · [Replay code](check_pacc.py)

## Reproduction

The six WEAVER runs used four CPU threads on Torch. On Empire, the CPU control replays used four threads and the PaFu-KV fits used eight, with PyTorch 2.6.0. Its GPU fits used PyTorch 2.11.0 with CUDA 13.0. Empire encoded the DINOv2 descriptors using Transformers 4.57.1 at checkpoint revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`.

The transferred FrameMorrow fits used these NYU Torch environments.

| Python | PyTorch | CUDA | GPU |
|---|---|---|---|
| 3.11.18 | 2.5.1+cu121 | 12.1 | NVIDIA H200 |
| 3.11.18 | 2.5.1+cu121 | 12.1 | NVIDIA L40S |

v5c has 2,976 DINOv2 episode arrays. The Empire source and Torch copy both hash to `e540eaa060efb4da4bdbe5a0a1a3d56abb5ebf4b7ba8df39de42c258a3a1b97b`. [Empire digest](dinov2_v5c_empire.json) · [Torch digest](dinov2_v5c_torch.json)

v5b has 2,976 DINOv2 episode arrays. The Empire source and Torch copy both hash to `2b7a8b79442eae23dbbb280d19486bd98307e388b88d7d07dc5ccd303f64a5a8`. [Empire digest](dinov2_v5b_empire.json) · [Torch digest](dinov2_v5b_torch.json)

The release revision is `4abc014237a2cb365c61a2bd43a2352bf541a772` of [the training and validation bundle](https://huggingface.co/datasets/cv-project-team5guys/pusht-hidden-cog-v1). The scorer checkpoints for the control replay are `<corpus>-ijepa/scorers/seed_<seed>.pt`. The evaluator also accepts the round-2 checkpoint layout produced by `pusht.retention`. Each site saves its compressor and FrameMorrow checkpoints under `<corpus>-ijepa/literature_checkpoints/`.

Run `scripts/encode/dinov2_pusht.py` for DINOv2 descriptors. Its `--verify-only fingerprint.json` option hashes each episode array in ID order. Run `scripts/evaluate/pusht_baselines.py` for per-seed metrics. The reproduction manifest supplies the version, seed, paths and resources. The control replay checks every published retention result for the same checkpoint. The one-frame, random-pair and exhaustive-pair references come from the original [predictor report](../pusht_cog_20261124/README.md).

[Per-seed MSE, +6 and +12 means, Slurm clusters and jobs, software versions and predictor hashes](summary.json). Per-episode errors, sibling decisions and discrete retained-frame indices are in the individual method files under `v5c/seed_*/` and `v5b/seed_*/`.
