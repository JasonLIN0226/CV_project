#!/bin/bash
#SBATCH --job-name=pt-clock
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PUSHT_ARCHIVE_REPO="${PUSHT_ARCHIVE_REPO:-$BM_REPO}"
export PUSHT_ARCHIVE_RUNS="$PUSHT_ARCHIVE_REPO/runs"
export PYTHONPATH="$BM_REPO/src:$BM_REPO:$PUSHT_ARCHIVE_REPO/src:$PUSHT_ARCHIVE_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
out="$BM_REPO/runs/pusht_query_shift_20261220"
args=(--work "$BM_SCRATCH/reproduction" --out "$out" --task "${SLURM_ARRAY_TASK_ID:-0}" --condition "${2:-balanced}")
case "$1" in
  world) exec python scripts/train_scorer/query_shift_world.py "${args[@]}" ;;
  projection) exec python scripts/prepare_data/query_shift_projection.py "${args[@]}" ;;
  precision) exec python scripts/evaluate/query_shift_precision.py "${args[@]}" ;;
  stages) exec python scripts/evaluate/query_shift_stages.py "${args[@]}" ;;
  bounds) exec python scripts/evaluate/query_shift_bounds.py "${args[@]}" ;;
  control*) exec python scripts/evaluate/query_shift_controls.py "${args[@]}" ;;
  cross) exec python scripts/evaluate/query_shift_controls.py "${args[@]}" --cross ;;
  space) exec python scripts/evaluate/query_shift_space.py "${args[@]}" --suite all ;;
  paired)
      # Both conditions run on the same accelerator, with independent checkpoints.
      for condition in balanced final; do
          python scripts/train_scorer/query_shift_selectors.py "${args[@]:0:6}" --condition "$condition" --suite "$3"
      done
      if [[ "$3" == terminal ]]; then
          for condition in balanced final; do
              python scripts/evaluate/query_shift_controls.py "${args[@]:0:6}" --condition "$condition" --cross
          done
      fi ;;
  selectors|extras) exec python "scripts/train_scorer/query_shift_${1}.py" "${args[@]}" --suite "${3:-all}" "${@:4}" ;;
  report) exec python scripts/aggregate_results/query_shift.py --out "$out" "${@:2}" ;;
  *) exit 2 ;;
esac
