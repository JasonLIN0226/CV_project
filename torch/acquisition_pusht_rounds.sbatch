#!/bin/bash
#SBATCH --job-name=acq-pusht-c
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
case "$1" in
    early) exec python scripts/prepare_data/acquisition_pusht_rounds.py "${args[@]}" --source "$BM_SCRATCH/pusht" ;;
    fit) exec python scripts/train_scorer/acquisition_pusht_rounds.py "${args[@]}" --seed "${seeds[i/2]}" ;;
    check) exec python scripts/train_scorer/acquisition_pusht_rounds_test.py -v ;;
    integration) exec python scripts/evaluate/acquisition_pusht_test.py --work "$work" ;;
    diagnose|score) exec python scripts/evaluate/acquisition_pusht.py "${args[@]}" --source "$BM_SCRATCH/pusht" --mode "$1" ;;
    report) exec python scripts/aggregate_results/acquisition_pusht_rounds.py --out "$out" ;;
    *) exit 2 ;;
esac
