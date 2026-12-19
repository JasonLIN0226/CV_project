#!/bin/bash
#SBATCH --job-name=acq-proj-probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:03:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
exec python scripts/evaluate/acquisition_projection_probe.py --scratch "$BM_SCRATCH" --mode validation
