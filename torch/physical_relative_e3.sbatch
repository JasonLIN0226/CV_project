#!/bin/bash
#SBATCH --job-name=relative-e3
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=runs/physical_relative_20261213/e3-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
export PYTHONPATH="$BM_REPO:$BM_REPO/src:$BM_REPO/src/bounded_memory/environments/pusht"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
work="$BM_SCRATCH/reproduction/physical_qualification_20261212"
exec "$work/env/bin/python" scripts/evaluate/physical_relative_e3.py --base "$BM_REPO" --work "$work" --out "$BM_REPO/runs/physical_qualification_20261212" --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
