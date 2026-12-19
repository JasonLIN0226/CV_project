#!/bin/bash
#SBATCH --job-name=physical-f1-audit
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:03:00
#SBATCH --output=runs/roadmap_20261212/physical-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work="$BM_SCRATCH/reproduction/physical_qualification_20261212"
exec "$work/env/bin/python" scripts/aggregate_results/physical_roadmap.py "$work" \
    "$BM_REPO/runs/physical_qualification_20261212" \
    "$BM_REPO/runs/roadmap_20261212/physical_${SLURM_JOB_ID:?}.json"
