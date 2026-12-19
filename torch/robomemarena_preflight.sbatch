#!/bin/bash
#SBATCH --job-name=rma-preflight
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=runs/%x-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
work="$BM_SCRATCH/reproduction/robomemarena"
python_bin="${RMA_PYTHON:-$BM_CONDA_ENV/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin=python3
fi
exec "$python_bin" scripts/evaluate/robomemarena_preflight.py \
    --prepare "$work/preflight" \
    --report "$BM_REPO/runs/robomemarena_preflight/${SLURM_JOB_ID:?}.json"
