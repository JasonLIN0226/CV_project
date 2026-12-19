#!/bin/bash
#SBATCH --job-name=acq-imitation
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
out="$BM_REPO/runs/acquisition_imitation_20261212"
save="$BM_SCRATCH/reproduction/acquisition_imitation_20261212"
if [[ $1 == matched-fit || $1 == matched-report ]]; then
    out="${out}_matched"
    save="${save}_matched"
fi
versions=(v5b v5c)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
args=(--save "$save" --work "$work" --out "$out" --version "${versions[i%2]}")
case "$1" in
    fit|matched-fit) exec python scripts/train_scorer/acquisition_pusht_imitation.py "${args[@]}" --seed "${seeds[i/2]}" ;;
    check) exec python scripts/train_scorer/acquisition_pusht_imitation.py --check --work "$work" ;;
    report) exec python scripts/aggregate_results/acquisition_pusht_imitation.py --out "$out" ;;
    matched-report) exec python scripts/aggregate_results/acquisition_pusht_imitation.py --out "$out" --hardware-matched ;;
    *) exit 2 ;;
esac
