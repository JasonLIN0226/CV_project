# Privileged PushT reader diagnostic

[Protocol and interpretation](protocol.md) · [Configuration](settings.json) · [Input and unit checks](../../scripts/train_scorer/pusht_reader_isolation_test.py) · [Reader fits and scoring](../../scripts/train_scorer/pusht_reader_isolation.py) · [Paired contrasts](../../scripts/aggregate_results/pusht_reader_isolation.py) · [Torch launcher](../../torch/pusht_reader_isolation.sbatch)

The three factors are preprocessing, exposure to the correct historical pair and reader training regime. The primary gain is the reduction in standardized forecast error when the correct pair is supplied in place of masked slots. All cells receive the same evaluation histories. This is a diagnostic with privileged cue timestamps and no selector. It does not measure whether a deployable policy can find those frames.

| Torch job | Stage | Receipt at submission |
|---|---|---|
| 26374964 | CPU preflight | Both variants passed synthetic tests, training-row alignment for all three seeds, and differentiable two-step checks for both regimes and projections |
| 26374991 | CPU fitting | Five completed. Distractor seed 17 stopped after about 16 minutes without a first checkpoint. |
| 26374992, 26374993 | Original validation and report | Superseded following the incomplete fit |
| 26375812 | Replacement CPU fit | Same seed, inputs, script and settings. Completed in 130 seconds. |
| 26375815 | CPU validation | Both tasks completed with all three seeds each |
| 26375816 | CPU paired report | [Results](results.md) and [family estimates](summary.json) completed |

Even fit indices denote v5b and odd indices denote v5c. Each successive pair uses reader seed 17, 29 or 43. Every task fits two recent readers and eight memory readers. The launcher accepts `check`, `fit`, `score` and `report` in that order.

Each variant's subdirectory contains `fit_<seed>.json` and `scores.json`. Checkpoints stay in the configured Torch scratch directory under `reproduction/pusht_reader_isolation_20261212`. The earlier studies are read only.
