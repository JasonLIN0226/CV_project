#!/bin/bash
#SBATCH --job-name=sparse-target
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:06:00
#SBATCH --output=runs/sparse_targets_20261214/fit-%A-%a.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
seeds=(17 29 43)
for arm in mixed16 cold16; do
    python scripts/train_scorer/sparse_targets.py "$BM_SCRATCH/reproduction" "${seeds[SLURM_ARRAY_TASK_ID]}" "$arm"
done
