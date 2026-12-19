#!/bin/bash
#SBATCH --job-name=a6-cue
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=runs/acquisition_adapter_cross_20261213/cue-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec python scripts/evaluate/acquisition_adapter_content.py "$BM_SCRATCH/reproduction" "$BM_REPO/runs/acquisition_adapter_cross_20261213" "$BM_SCRATCH/pusht"
