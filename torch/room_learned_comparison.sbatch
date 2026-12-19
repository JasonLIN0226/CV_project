#!/bin/bash
#SBATCH --job-name=room-learned
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=runs/room_learned_comparison_20261212/job-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} == diagnostics ]]; then
    exec python scripts/aggregate_results/room_learned_diagnostics.py
fi
exec python scripts/aggregate_results/room_learned_comparison.py "$@"
