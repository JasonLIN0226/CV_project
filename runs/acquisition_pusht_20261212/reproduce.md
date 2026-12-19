# Reproducing the PushT development studies

Run all compute under Torch Slurm, using the Mutagen-synced repository and its existing project account. Work directories are versioned under the shared scratch root. Keep earlier results immutable. Use new scratch and report directory names for independent reruns.

| Stage | Entry point and argument | Resource | Ordering |
|---|---|---|---|
| A preparation | [Launcher](../../torch/acquisition_pusht.sbatch) with `pack` | CPU, 8 threads, 48 GB, array 0–1 | [Observation-only preprocessing](../../scripts/prepare_data/acquisition_pusht.py) |
| A unit checks | Same, `check` | CPU, 2 threads, 8 GB | [Small graph checks](../../scripts/train_scorer/acquisition_pusht_test.py) |
| Integration | [Round launcher](../../torch/acquisition_pusht_rounds.sbatch) with `integration` | CPU, 4 threads, 10 GB | After preparation. [Short end-to-end CPU checks](../../scripts/evaluate/acquisition_pusht_test.py) |
| A fits | A launcher, `fit` | One GPU, 4 CPU threads, 24 GB, array 0–5 | After A preparation and checks. [Train and score](../../scripts/train_scorer/acquisition_pusht.py) |
| A report | A launcher, `report` | CPU, 2 threads, 6 GB | After all six A tasks. [Paired estimates](../../scripts/aggregate_results/acquisition_pusht.py) |
| A diagnostics | Round launcher, `diagnose` | CPU, 4 threads, 12 GB, array 0–1 | After A fits and report. [Separate post-fit diagnostic](../../scripts/evaluate/acquisition_pusht.py) |
| C early targets | Round launcher, `early` | CPU, 2 threads, 8 GB, array 0–1 | After A inputs. [Earlier observations](../../scripts/prepare_data/acquisition_pusht_rounds.py) |
| C tests | Round launcher, `check` | CPU, 2 threads, 8 GB | [Causality and freezing checks](../../scripts/train_scorer/acquisition_pusht_rounds_test.py) |
| C fits | Round launcher, `fit` | One GPU, 4 CPU threads, 24 GB, array 0–5 | After A review, C inputs and C tests. [Matched rounds](../../scripts/train_scorer/acquisition_pusht_rounds.py) |
| C scores | Round launcher, `score` | CPU, 4 threads, 12 GB, array 0–1 | After all C fits. [Read-only evaluation](../../scripts/evaluate/acquisition_pusht.py) |
| C report | Round launcher, `report` | CPU, 2 threads, 6 GB | After both C scores and A diagnostics. [Paired estimates](../../scripts/aggregate_results/acquisition_pusht_rounds.py) |
| A5 and joint tests | [Additional launcher](../../torch/acquisition_pusht_extra.sbatch) with `check` | CPU, 2 threads, 8 GB | [Masked readout and joint gradients](../../scripts/train_scorer/acquisition_pusht_extra_test.py) |
| A5 and joint training | Additional launcher, `fit` | One GPU, 4 CPU threads, 24 GB, array 0–5 | After C fits and additional checks. [Training and scoring](../../scripts/train_scorer/acquisition_pusht_extra.py) |
| A5 and joint report | Additional launcher, `report` | CPU, 2 threads, 6 GB | After additional fits and C summary. [Paired estimates](../../scripts/aggregate_results/acquisition_pusht_extra.py) |
| Visual signal audit | [Signal launcher](../../torch/acquisition_pusht_signal.sbatch) with `initial`, `rounds`, `additional` | CPU, 4 threads, 16 GB, array 0–1 | After A diagnostics, C report and additional report, respectively. [Post-fit read-only audit](../../scripts/evaluate/acquisition_pusht_signal.py) |

Each launcher consumes a Slurm array index. Even indices select v5b, odd indices v5c. Indices 0 and 1 use reader seed 17, 2 and 3 use seed 29, and 4 and 5 use seed 43. Paired selector seeds are 113, 127 and 149, respectively. The jobs for one reader–selector pair run every matched arm in one allocation. The saved reader provenance records hardware and implementation versions. The labels “terminal” and “control” refer to the same families evaluated at two different forecast origins. They are not independent populations.

The A data pack uses only per-frame frozen I-JEPA arrays and observed normalized actions. The A training path blocks direct access to legacy checkpoints, raw archives, development inputs, family lists, and evaluation-only files, and accepts an allowlist of five training tensor names. Family identifiers support split checks, paired evaluation and uncertainty estimates. Privileged cue labels appear only in the separate diagnostic process. Private training artifacts and checkpoints stay on Torch. Model selection uses the prespecified final checkpoints. The separately reserved evaluation split is never scored.

