# SPACE on Assembly101 · 14 December 2026

**Blocked before training. No native score.** The earlier [PushT comparison](../space_pusht_20261212/README.md) used a different world model and task. The [paper’s Table 1](https://arxiv.org/html/2609.32592v1#S5.T1) reports action NLL 3.6291 for SPACE and 3.6315 for Reservoir. Those are the authors’ numbers.

## Three independent prerequisites

1. **Features.** [Assembly101](https://huggingface.co/datasets/cvml-nus/assembly101) requires an account to accept its access conditions. A metadata request for [C10095_rgb.zip](https://huggingface.co/datasets/cvml-nus/assembly101/tree/main/TSM_features) returned HTTP 403. The archive is 33,956,379,008 bytes. Neither the checkout, project nor local Hugging Face cache contained the feature bank. No gated files were downloaded.
2. **Training code or fitted artifacts.** The public controller and conversion CLI loaded. The [predictor](https://github.com/GilliaN-HJ/SPACE/blob/5a073bcc303f006834bfb6ae0010c11747ded615/scripts/train_predictor.py#L14), basis and bank scripts all failed on import. The pinned [source tree](https://github.com/GilliaN-HJ/SPACE/tree/5a073bcc303f006834bfb6ae0010c11747ded615/src/memory_jepa) lacks `memory_jepa/data/latent_dataset.py`. GitHub main matched the checkout and there were [no releases](https://github.com/GilliaN-HJ/SPACE/releases). A faithful run needs the authors’ loader and sampling rules or their fitted JEPA, basis and utility banks.
3. **Evaluation.** The [published protocol](https://arxiv.org/html/2609.32592v1#S4.SS2) fits a 24-verb decoder on training data and measures future-action NLL on ten validation participants across three seeds. The [released pipeline](https://github.com/GilliaN-HJ/SPACE/blob/5a073bcc303f006834bfb6ae0010c11747ded615/scripts/train_assembly101.py#L14) stops at utility banks. It supplies neither the downstream decoder nor the MABS evaluator. Reimplementations should be identified explicitly.

## Split compatibility

SPACE uses [its own 29/10/9 participant partition](https://github.com/GilliaN-HJ/SPACE/blob/5a073bcc303f006834bfb6ae0010c11747ded615/scripts/prepare_assembly101_tsm.py#L17-L38). I ran its parser on the official [recording catalog](https://github.com/assembly-101/assembly101-download-scripts/blob/01835b08aebe563148bea21a7be7a7674bc432cb/recording_names.txt) and [TSM training and validation lists](https://github.com/assembly-101/assembly101-action-recognition/tree/00d3c3bb3af75ce38ae406614a7cb034aecdebc0/TSM-action-recognition/data). The latter share 37 participants. Counts below refer to distinct recordings before feature availability and the 120-token minimum. No test annotations were read.

| C10095 recording IDs | SPACE train | SPACE validation | SPACE test |
|---|---:|---:|---:|
| TSM train | 134 | 43 | 34 |
| TSM validation | 34 | 14 | 14 |
| Catalog entries absent from both | 54 | 19 | 16 |

Only 14 of 62 TSM validation recordings belong to SPACE validation. Match [fine-grained verb labels](https://github.com/assembly-101/assembly101-annotations/tree/01651287eec9778bdf1de20e91e4b3162cccd770/fine-grained-annotations) from the [official CSV directory](https://huggingface.co/datasets/cvml-nus/assembly101/tree/main/annotations/fine-grained-annotations) by recording, camera and 30 Hz frame index. Audit coverage against the converted SPACE train/validation manifest. Preserve 16 slots, eight recent tokens, stride 15 and horizons 1/4/16/64. Fit every model on SPACE training participants only.

One additional reproduction choice concerns delayed credit. The [paper](https://arxiv.org/html/2609.32592v1#S3.SS2) specifies Reservoir continuation. The [native bank builder’s rollout](https://github.com/GilliaN-HJ/SPACE/blob/5a073bcc303f006834bfb6ae0010c11747ded615/scripts/training_utils.py#L217-L223) samples subsequent evictions uniformly across 17 candidates. Report which is used.

[Local preflight and split counts](space_preflight.json) · [Read-only checker](../../scripts/evaluate/native_space_preflight.py). Run `python -B scripts/evaluate/native_space_preflight.py /path/to/SPACE --public-splits` to repeat the checks. The local import check used Python 3.12 and PyTorch 2.6. The missing source file was verified independently with Git.
