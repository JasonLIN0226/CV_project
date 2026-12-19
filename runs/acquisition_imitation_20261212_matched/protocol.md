# Hardware sensitivity of the PushT supervision comparison

This supplement keeps the [original analysis](../acquisition_imitation_20261212/protocol.md) and its six fits per arm intact. It follows discovery of a GPU and PyTorch mismatch for clean reader 17. The selection rule was set before the complete paired report.

For every reader and rendering use the original observed-future fit. Reuse its original imitation fit whenever GPU model and PyTorch version both match. Otherwise repeat only imitation on the observed arm's hardware class and software version with unchanged reader, seeds, inputs, updates, objective and evaluation. Require all six pairs to match before reporting the sensitivity analysis. Choose repeats by environment only, regardless of their scores. Count repeat costs separately. The original result remains primary.

The common training budget per fit is 3,541,392 pair forecasts, 2,880 recent forecasts and 1,350 selector updates. Imitation additionally uses 2,880 full-history forecasts. This comparison checks sensitivity to the execution environment. It cannot remove the extra cost of the full reference, establish identical floating-point execution, or provide fresh validation families.

## Reproduction

The [launcher](../../torch/acquisition_pusht_imitation.sbatch) uses the original training code for `matched-fit` and writes separate checkpoints and scores. Task 0 is clean reader 17 with selector seed 113. Its original observed arm used H200 with PyTorch 2.5.1, and its imitation arm used RTX PRO 6000 with PyTorch 2.9.1. Torch job 26376064 requests an H200 for that repeat.

The [paired report](../../scripts/aggregate_results/acquisition_pusht_imitation.py) runs in `matched-report` mode under job 26376216 after the original report and repeat. It checks GPU model, PyTorch version, source hashes, frozen checkpoint, preprocessing, validation data, seeds and training counts. The report must fail if a mismatched pair lacks a corresponding repeat. A queued job supplies no outcome.

The last original fit, distractor reader 43 with selector seed 149, ran on H200 with PyTorch 2.5.1. Its observed-future counterpart used RTX PRO 6000 with PyTorch 2.9.1. Job 26376216 stopped because this second repeat was missing. The predeclared rule also applies to this pair. Job 26408780 requests task 5 on RTX PRO 6000 and job 26408781 reruns the report after it succeeds.
