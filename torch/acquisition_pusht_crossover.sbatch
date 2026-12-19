#!/bin/bash
#SBATCH --job-name=acq-cross
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
work="$BM_SCRATCH/reproduction"
out="$BM_REPO/runs/acquisition_crossover_20261212"
versions=(v5b v5c)
splits=(train validation)
i=${SLURM_ARRAY_TASK_ID:-0}
args=(--work "$work" --out "$out")
case "${1:?}" in
  pack) exec python scripts/prepare_data/acquisition_pusht_crossover.py "${args[@]}" --source "$BM_SCRATCH/pusht" --version "${versions[i%2]}" --split "${splits[i/2]}" ;;
  check) exec python tests/pusht/test_acquisition_crossover.py -v ;;
  warm-interim) exec python scripts/aggregate_results/acquisition_pusht_warm_interim.py --out "$BM_REPO/runs/acquisition_warm_20261212" ;;
  fit) exec python scripts/train_scorer/acquisition_pusht_crossover.py "${args[@]}" --task "${SLURM_ARRAY_TASK_ID:?}" ;;
  report) exec python scripts/aggregate_results/acquisition_pusht_crossover.py "${args[@]}" --source "$BM_SCRATCH/pusht" "${@:2}" ;;
  *) exit 2 ;;
esac
