#!/bin/bash
#SBATCH --job-name=acq-transfer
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
out="$BM_REPO/runs/acquisition_transfer_20261212"
versions=(v5b v5c)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
save="${2:-$BM_SCRATCH/reproduction/acquisition_transfer_20261212}"
args=(--save "$save" --work "$work" --out "$out" --version "${versions[i%2]}")
case "$1" in
    fit) exec python scripts/train_scorer/acquisition_pusht_transfer.py "${args[@]}" --seed "${seeds[i/2]}" ;;
    check) exec python scripts/train_scorer/acquisition_pusht_transfer.py --check --work "$work" ;;
    report) exec python scripts/aggregate_results/acquisition_pusht_transfer.py --out "$out" ;;
    *) exit 2 ;;
esac
