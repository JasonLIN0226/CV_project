#!/bin/bash
#SBATCH --job-name=acq-pusht-sign
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
if [[ ${SLURM_JOB_PARTITION:-} == rtx6000* ]]; then
    conda activate "${BM_RTX_CONDA_ENV:-/scratch/$USER/miniconda3/envs/autoeval}"
else
    conda activate "$BM_CONDA_ENV"
fi
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
work="$BM_SCRATCH/reproduction/acquisition_pusht_20261212"
out="$BM_REPO/runs/acquisition_pusht_20261212"
versions=(v5b v5c)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
args=(--work "$work" --out "$out" --version "${versions[i%2]}")
exec python scripts/evaluate/acquisition_pusht_signal.py "${args[@]}" --source "$BM_SCRATCH/pusht" --stage "$1"
