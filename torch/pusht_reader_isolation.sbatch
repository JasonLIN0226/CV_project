#!/bin/bash
#SBATCH --job-name=pusht-isolate
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
out="$BM_REPO/runs/pusht_reader_isolation_20261212"
versions=(v5b v5c)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
args=(--stage "$1" --out "$out" --work "$BM_SCRATCH/reproduction" --source "$BM_SCRATCH/pusht" --version "${versions[i%2]}")
case "$1" in
    check) exec python scripts/train_scorer/pusht_reader_isolation_test.py "${args[@]}" ;;
    fit) exec python scripts/train_scorer/pusht_reader_isolation.py "${args[@]}" --seed "${seeds[i/2]}" ;;
    score) exec python scripts/train_scorer/pusht_reader_isolation.py "${args[@]}" ;;
    report) exec python scripts/aggregate_results/pusht_reader_isolation.py --out "$out" ;;
    *) exit 2 ;;
esac
