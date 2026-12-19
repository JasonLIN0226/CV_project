#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --job-name=slider-mesh
#SBATCH --output=runs/physical_qualification_resolution_20261212/job-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
export PYTHONPATH="$BM_REPO:$BM_REPO/src:$BM_REPO/src/bounded_memory/environments/pusht"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
py="$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python"
study=physical_qualification_resolution_20261212
exec "$py" scripts/evaluate/physical_qualification_resolution.py --out "$BM_REPO/runs/$study" --work "$BM_SCRATCH/reproduction/$study/$SLURM_JOB_ID"
