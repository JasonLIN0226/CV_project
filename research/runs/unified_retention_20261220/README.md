# Four-task rerun on Torch

[Default results](results.md) · [Training protocol](protocol.md) · [Selector tuning](../unified_tuning_20261220/README.md)

Each task calls the same actor, minibatch update, leave-one-out cost-to-go estimator and greedy evaluation in [unified_retention.py](../../scripts/train_scorer/unified_retention.py). The per-task adapters provide causal inputs, frozen predictions and measured outcomes. Motion averages the same three frozen world models in every fit. PushT uses its all-query checkpoints. A physical action is the frozen planner's highest-scoring load among 64 options. Only the two stored records are available when it chooses.

## Execution ledger

| Work | Slurm array or job | Evaluation |
|---|---|---|
| Sampled estimation and replay tests | 27391746 | 12 passed |
| Motion | 27392122 | check2 paired scenes 1312–1823 |
| Modified FetchSlide | 27392118 | 64 held-out fixtures |
| PushT without distractors | 27391749 task 0, 27392351 tasks 1 and 2 | 32 validation triplets |
| PushT with distractors | 27392352 | 32 validation triplets |
| Cued turn | 27392373 | Original 96 validation pairs |
| Cued-turn controls | 27392826 | Same validation pairs, all ten compressor restarts per world model |
| Cued-turn precision verification | 27393913 | 280 frames, eight original episodes |
| Cued-turn held-out features | 27394166, 27395634, 27395635 | Eight CPU shards, with a restart of the stalled third shard, check and merge |
| Held-out replay | 27395637, 27395639 | Same fitted policies and original controls |

Index 0, 1 or 2 denotes model/run 17, 29 or 43 respectively. Selector seeds are 113, 127 and 149. The default clean PushT seed 17 used a GPU. Other default fits run on CPU. Compare numbers of decisions and actual frozen-model requests separately from device time.

The original cued-turn test features were unavailable. Re-encoding a known validation sequence gave a relative discrepancy of 0.0004224 on A100, above the 0.0001 limit. The reference pixels and encoder metadata matched. The final one-frame batch agreed closely while all two-frame batches differed. Pinning Pillow alone left this discrepancy in place. Rounding only the first convolution's operands to TF32 precision on paired batches reduced the five-frame relative error to 0.0000046. Keeping the original absolute and relative tolerances, we verified all 35 frames in each of eight validation episodes, two siblings at indices 0, 17, 54 and 95. This reproduces the cached numerical behavior to tolerance. The test protocol checks the same eight episodes again before merging the generated features. The held-out evaluation uses the saved validation-run weights without a second fit.

## Reproduction

Edit locally and sync through the scoped cv-project-torch-query-shift Mutagen session. On Torch its root is ~/cv-query-shift-20261220. Inputs live in /scratch/$USER/CV_project, /scratch/$USER/cv_project_runs, ~/cv-query-weights-20261220 and ~/cv-unified-fetch-20261220. The last path contains the existing physical outcomes shared through cv-project-torch-unified-fetch. The broader project sync hit a staging quota and is paused. The working sync covers the new scripts, job files and run records.

From a clean output directory with the same protocol and assets, submit the following from the scoped project root. Jobs refuse to overwrite completed fits.

```bash
export PUSHT_ARCHIVE_REPO=/scratch/$USER/CV_project
export BM_SCRATCH=/scratch/$USER/cv_project_runs
export GATE_HOLDOUT=$HOME/cv-query-weights-20261220/unified_gate_v1
submit_retention() { bash torch/submit_unified_retention.sh "$@"; }
test_job=$(submit_retention check test 0)
motion=$(submit_retention motion cpu 0-2 "$test_job")
fetch=$(submit_retention fetch cpu 0-2 "$test_job")
clean0=$(submit_retention clean gpu 0 "$test_job")
clean12=$(submit_retention clean video 1-2 "$test_job")
distractors=$(submit_retention distractors video 0-2 "$test_job")
gate=$(UNIFIED_GATE_VARIANT=validation submit_retention gate cpu 0-2 "$test_job")
controls=$(submit_retention validation cpu 0-2 "$test_job")
submit_retention report cpu 0 "$motion:$fetch:$clean0:$clean12:$distractors:$gate:$controls"
gate_stage() {
    sbatch --parsable --account=torch_pr_147_courant --partition=cpu_short --cpus-per-task=4 --mem=12G \
        --time=01:45:00 --output="$PWD/runs/unified_retention_20261220/logs/gate-%A-%a.log" \
        "${@:2}" torch/unified_gate_pinned.sbatch "$1"
}
shards=$(gate_stage shard --array=0-7)
prep=$(gate_stage merge --dependency="afterok:$shards" --kill-on-invalid-dep=yes)
paired=$(submit_retention holdout cpu 0-2 "$prep:$gate")
comparison=$(submit_retention replay cpu 0-2 "$prep")
submit_retention report cpu 0 "$paired:$comparison"
```

The report validates source digests, seed identities, row order, sibling groups, memory legality, training volume and stored policies. Use the job logs to distinguish incomplete evaluation from a lost comparison. A blank cell is never scored as zero.
