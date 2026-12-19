#!/bin/bash
#SBATCH --job-name=acq-delay
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
args=(--work "$BM_SCRATCH/reproduction" --out "$BM_REPO/runs/acquisition_delay_20261213")
i=${SLURM_ARRAY_TASK_ID:-0}
case "${1:?}" in
    pack) exec python scripts/prepare_data/acquisition_delay.py "${args[@]}" --source "$BM_SCRATCH/pusht" --task "$i" ;;
    check) exec python tests/pusht/test_acquisition_delay.py -v ;;
    fit|score)
        if [[ $1 == fit ]]; then
            python scripts/train_scorer/acquisition_delay.py "${args[@]}" --task "$i"
        fi
        exec python scripts/evaluate/acquisition_delay.py "${args[@]}" --task "$i" ;;
    report) exec python scripts/aggregate_results/acquisition_delay.py "${args[@]}" "${@:2}" ;;
    *) exit 2 ;;
esac
