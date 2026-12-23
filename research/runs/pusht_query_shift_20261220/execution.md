# Running the PushT time control

The [protocol](protocol.md) specifies the questions and the [results](results.md) list coverage. All fits use Torch compute nodes. Array indices 0 through 5 alternate clean and distractor inputs for seeds 17, 29, 43. The reference checkpoint and training tensors come from the A6 and crossover archives. Model outputs are isolated by rendering, world model seed and condition. The two world-model stages are frozen before the selector is fit.

## Reproducing the run

Use the original acquisition checkout and its verified A6, crossover, and transfer archives. Source the cluster settings in the synced checkout. If the archives are in a separate read-only checkout, set PUSHT_ARCHIVE_REPO to its root. PUSHT_WORK_ROOT can point to separate writable storage for new weights. Otherwise both default to the original experiment paths. To keep the training inputs unchanged, BM_SCRATCH still identifies the original feature bank. Only submit the jobs from a login node. The individual commands below assume the previous stage has completed. For concurrent submission use Slurm aftercorr on corresponding array elements, or afterok for entire stages. Use a fresh output directory when changing the design.

```bash
source torch/cluster.sh
function submit_query_stage() { bash torch/submit_query_shift.sh one "$@"; }
submit_query_stage projection allpca pca 0-1 ''
for model in final balanced uniform exposure allpca replica; do
    submit_query_stage world "$model" cpu 0-5 ''
done
# After world models are frozen
for model in final balanced uniform exposure allpca replica; do
    submit_query_stage controls "$model" cpu 0-5 ''
    if [[ "$model" != replica ]]; then submit_query_stage bounds "$model" cpu 0-5 ''; fi
done
for model in final balanced; do submit_query_stage space "$model" cpu 0-5 ''; done
for start in terminal cold mixed; do submit_query_stage paired balanced paired 0-5 '' "$start"; done
for model in uniform exposure allpca; do submit_query_stage selectors "$model" gpu 0-5 '' terminal; done
for arm in pacc_full pafu; do submit_query_stage extras balanced baseline 0-5 '' "$arm" --also-final; done
submit_query_stage extras balanced recurrent 0-5 '' pacc_recurrent --also-final
for arm in fm_ijepa_online fm_dinov2_online fm_ijepa_published fm_dinov2_published; do
    submit_query_stage extras balanced extra 0-5 '' "$arm" --also-final
done
submit_query_stage precision final fit 0-5 ''
submit_query_stage stages balanced cpu 0-5 ''
# Use --partial during the run. For strict verification after all stages finish use the job script directly.
sbatch -A "$BM_ACCOUNT" -p cpu_short -c 4 --mem=8G -t 00:15:00 torch/query_shift.sbatch report
```

## Launch record

Torch scratch reached its quota. The original checkout remains intact and the broad sync is paused. A separate two-way Mutagen session named cv-project-torch-query-shift stages only the study files in Torch home. Frozen data and the original scripts are read in place. Earlier unstarted GPU reservations for world models were replaced with CPU fits. Superseded pending starts were regrouped to run final and balanced together on the same GPU. The exposure sensitivity, online I-JEPA FrameMorrow and both published-style FrameMorrow variants were moved from single-model queues to a compatible multi-GPU-type queue while pending. The online DINOv2 seed 113 clean run was preempted after epoch seven. The retry uses the same saved checkpoint for the remaining epochs. The pending recurrent compressor array moved to the CPU queue with a longer time allowance. The original final control task 5 was superseded by the complete rerun that also evaluates the historical selector.

| Stage | Slurm array |
|---|---|
| Original weights, new output projection | 27266656, 27266657 |
| Balanced, uniform, exposure, all-time projection, final replica fits | 27266913, 27266914, 27266810, 27266918, 27267357 |
| Corresponding controls, including original | 27267047, 27267151, 27267147, 27267152, 27267358, 27267146 |
| SPACE, WEAVER and rules for original, balanced | 27266712, 27267054 |
| Hindsight limits for balanced, original, exposure, uniform, all-time projection | 27267512, 27267515, 27267516, 27267523, 27267524 |
| Paired terminal, cold and mixed starts | 27267920, 27267929, 27267931 |
| Sensitivity fits on exposure, uniform, all-time projection | 27287676, 27267227, 27267228 |
| PaFu-KV and full-prefix compressor | 27267705 (index 1 moved to 27273143), 27267702 |
| Recurrent compressor and FrameMorrow variants | 27270927 (index 0 resumed in 27273142), 27267165 (index 0 resumed in 27307084), 27302796, 27287677, 27287678 |
| Numerical replay of archived warm-start costs | 27291225 |
| Crossed timing of the recent model and history adapter, interim report | 27309882, 27309910 |
| Reports after bounds, CPU baselines, primary pair, all arrays | 27268015, 27268016, 27268017, 27268018, 27270928, 27273145, 27273146, 27287715, 27287716, 27302800, 27307085, 27307089 (strict) |

The report checks per-stage receipts, model identity, training budgets, per-episode horizon scores and episode ordering before constructing paired intervals. The strict report requires the 222 main stages plus 12 fixed-selector cross-evaluations, 30 hindsight bounds, six numerical replays and six crossed timing experiments. Each crossed timing experiment fits both missing combinations and replays the two original combinations on the same episodes.
