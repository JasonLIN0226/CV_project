#!/bin/bash
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
archive="${PUSHT_ARCHIVE_REPO:-/scratch/$USER/CV_project}"
source "$archive/torch/cluster.sh"
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PUSHT_ARCHIVE_REPO="$archive" PUSHT_ARCHIVE_RUNS="$archive/runs" BM_REPO="$archive"
export PYTHONPATH="$PWD:$PWD/src:$archive/src:$archive"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export UNIFIED_FETCH_TEST="${UNIFIED_FETCH_TEST:-$HOME/cv-unified-fetch-20261220/actions.npz}"
root=runs/sampled_value_20261221
modes=(ac fqi corrected)
seeds=(17 29 43)
idx=${SLURM_ARRAY_TASK_ID:-0}
case "$1" in
    check) exec python -m scripts.train_scorer.check_sampled_value ;;
    dev|fit)
        n=3
        if [[ "$1" == dev ]]; then n=2; fi
        exec python -m scripts.train_scorer.sampled_value "$1" fetch/pickup "${modes[idx/n]}" "${seeds[idx%n]}" "$root" ;;
    report) exec python -m scripts.aggregate_results.sampled_value_fetch "$root" "${modes[@]}" ;;
    run) shift; exec python -m "$@" ;;
    *) exit 2 ;;
esac
