#!/bin/bash
#SBATCH --job-name=acq-cue-count
#SBATCH --time=00:12:00
#SBATCH --cpus-per-task=3
#SBATCH --mem=10G
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
exec python scripts/evaluate/acquisition_pusht_cue_count.py --source "$BM_SCRATCH/pusht" \
    --work "$BM_SCRATCH/reproduction/acquisition_pusht_20261212" \
    --out "$BM_REPO/runs/acquisition_pusht_20261212"
