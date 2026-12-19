# Torch execution ledger

All jobs use the project account from the synced Torch configuration. The local source tree and reports synchronize via Mutagen. Calculations, including tests, run inside Slurm jobs.

## Completed comparisons · 12 December

The [initial fits](results.md), [successive adaptation rounds](round_results.md) and [joint updates](additional_results.md) have paired reports for both renderings and all three seeds. The [clean](v5b/signal_additional.md) and [distractor](v5c/signal_additional.md) content checks are available. These comparisons use annotation-free readers. The [original frozen reader study](../optimization_pusht_20261212/README.md) and the [privileged reader diagnostic](../pusht_reader_isolation_20261212/README.md) are separate.

## Earlier snapshot · 12 December, 02:21 EST

Both preparation tasks, both earlier-target tasks, all three unit-test jobs, the integration check, all six A fits and the primary paired report exited successfully. [Core results](results.md) and [interpretation](README.md) are available locally. C tasks 1 and 2 completed. Task 3 was running. Tasks 0, 4 and 5 were eligible and waiting for the one-at-a-time array limit. The scheduler cleared the early dependency for task 0 once the last A task completed.

The separate A diagnostic was waiting for CPU priority. Torch had already assigned it to the general CPU partitions. A request to change the still-dependent signal job's partition returned an unspecified error, so that job remained in its original partition. All pending dependencies below were verified in Slurm. No tasks were restarted. Queue delay is separate from runtime. The completed C tasks took 313 and 314 seconds each.

The dependent jobs write these files.

| Stage | Generated files |
|---|---|
| Separate A diagnostics | `v5b/diagnostic.json` and `v5c/diagnostic.json` |
| C paired outcomes | `round_results.md` and `round_summary.json` |
| A5 and joint outcomes | `additional_results.md` and `additional_summary.json` |
| Visual signal audit | Each variant’s `signal_initial.md`, `signal_rounds.md` and `signal_additional.md` with companion JSON |

## Ordered submissions

| Stage | Slurm job or array | Depends on |
|---|---|---|
| Observation preparation | 26367428 | Existing I-JEPA observation arrays |
| Acquisition unit tests | 26367494 | Synthetic inputs |
| Early targets | 26367944 | Prepared observations |
| Round unit tests | 26367927 | Synthetic inputs |
| Integration checks | 26368227 | Prepared observations and earlier targets |
| A reader and selector fit and scoring | 26368395 | Preparation and acquisition checks |
| A aggregation | 26368396 | 26368395 |
| A separate diagnostic | 26368397 | 26368396 |
| C round fits | 26368908 | Each successful matching task of 26368395 |
| C scoring | 26368914 | 26368908 |
| C aggregation | 26368919 | 26368914, 26368397 |
| A5 and joint tests | 26369553 | Synthetic inputs |
| A5 and joint fits and scoring | 26369639 | 26368908 and the passed tests |
| A5 and joint aggregation | 26369642 | 26369639, 26368919 |
| A visual-signal audit | 26369814 | 26368397 |
| C visual-signal audit | 26369815 | 26368919 |
| A5 and joint visual-signal audit | 26369816 | 26369642 |
| [Cue-count and timestamp-matched intervention](cue_count.md) | 26373572 | Completed on both development renderings and all three seed pairs. Reads the frozen initial readers and prior diagnostic scores. |

The initial A GPU reservation 26367520 and its dependent report 26367600 and diagnostic 26367867 were cancelled while pending to allow backfill on more GPU types. No run from that chain had started. The replacement runs every arm of a matched comparison within one allocation. Different variants, seeds and subsequent studies can use different GPUs. The reports include hardware and software provenance. Cross-stage differences do not isolate hardware changes.

The Slurm array suffix picks a variant and seed using [the launch mapping](reproduce.md). Per-task JSON can contain the actual Slurm task job ID instead of the array base ID. Persistent model files stay under the configured Torch scratch directory in `reproduction/acquisition_pusht_20261212/{v5b,v5c}/reader_{17,29,43}`. The three original checkpoints are the recent and residual readers, the selector and the terminal pair table. Each task records SHA256 hashes and verifies the initial artifacts before continuation. The rounds and additional subdirectories contain later checkpoints. The JSON in this folder contains numerical results and provenance.
