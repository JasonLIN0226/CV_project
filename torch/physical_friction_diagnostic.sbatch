#!/bin/bash
#SBATCH --job-name=friction-ties
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=runs/physical_friction_20261213/diagnostic-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python"
exec "$py" scripts/evaluate/physical_friction_diagnostic.py --work "$BM_SCRATCH/reproduction/physical_friction_20261213" --out "$BM_REPO/runs/physical_friction_20261213"
