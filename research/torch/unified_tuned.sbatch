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
export UNIFIED_FETCH_TEST="${UNIFIED_FETCH_TEST:-$HOME/cv-unified-fetch-20261220/actions.npz}"
cells=(gate/validation motion/stats pusht/clean pusht/distractors fetch/pickup)
seeds=(17 29 43)
idx=${SLURM_ARRAY_TASK_ID:-0}
case "$1" in
    diagnostic) exec python -m scripts.aggregate_results.unified_fetch_diagnostic ;;
    device) exec python -m scripts.train_scorer.unified_device_check "$2" ;;
    check)
        python -m scripts.train_scorer.check_unified_tuning
        python -m scripts.aggregate_results.select_unified --partial
        ;;
    dev)
        cell=${cells[$2]}
        width=$3
        seed=${seeds[$((idx%2))]}
        first=$((idx/2*width))
        indices=()
        for ((i=first;i<first+width;i++)); do indices+=("$i"); done
        python -m scripts.train_scorer.unified_tuned dev "$cell" "$seed" "${indices[@]}"
        ;;
    partial) exec python -m scripts.aggregate_results.select_unified --partial ;;
    select) exec python -m scripts.aggregate_results.select_unified ;;
    fit) exec python -m scripts.train_scorer.unified_tuned fit "${cells[$2]}" "${seeds[$idx]}" ;;
    replay) exec python -m scripts.train_scorer.unified_tuned replay gate/validation "${seeds[$idx]}" ;;
    report) exec python -m scripts.aggregate_results.unified_tuned ;;
    *) exit 2 ;;
esac
