#!/bin/bash
#SBATCH --job-name=a6-sampled
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
args=(--work "$BM_SCRATCH/reproduction" --out "$BM_REPO/runs/acquisition_sampled_20261213")
case "${1:?}" in
  test) exec python -m unittest discover -s tests/pusht -p test_acquisition_sampled.py -v ;;
  fit) exec python scripts/train_scorer/acquisition_sampled.py "${args[@]}" --task "${SLURM_ARRAY_TASK_ID:?}" ;;
  report) exec python scripts/aggregate_results/acquisition_sampled.py "${args[@]}" "${@:2}" ;;
  *) exit 2 ;;
esac
