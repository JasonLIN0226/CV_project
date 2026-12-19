#!/bin/bash
#SBATCH --job-name=e4-physics
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=runs/physical_transfer_20261213/%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
export PYTHONPATH="$BM_REPO:$BM_REPO/src:$BM_REPO/src/bounded_memory/environments/pusht"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
exec "$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python" scripts/evaluate/physical_transfer_diagnose.py \
 --work "$BM_SCRATCH/reproduction" --out "$BM_REPO/runs/physical_transfer_20261213" \
 --base "${PUSHT_V4_BUILD:-/projects/work/yang-lab/users/yz12129/CV_project/build}" --workers "$SLURM_CPUS_PER_TASK"
