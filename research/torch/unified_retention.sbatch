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
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1
if [[ "$1" == clean || "$1" == distractors ]]; then
    export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
fi
if [[ -z "${UNIFIED_FETCH_TEST:-}" && -f "$HOME/cv-unified-fetch-20261220/actions.npz" ]]; then
    export UNIFIED_FETCH_TEST="$HOME/cv-unified-fetch-20261220/actions.npz"
fi
if [[ "$1" == report ]]; then
    exec python -m scripts.aggregate_results.unified_retention
fi
if [[ "$1" == check ]]; then
    cd "$archive"
    python -m pytest -q -p no:cacheprovider tests/pusht/test_sampled_risk.py tests/pusht/test_sampled_replay.py
    exit
fi
if [[ "$1" == prep ]]; then
    export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    exec python -m scripts.train_scorer.unified_gate_prepare
fi
seeds=(17 29 43)
if [[ "$1" == holdout ]]; then
    exec python -m scripts.train_scorer.unified_gate_score --seed "${seeds[$SLURM_ARRAY_TASK_ID]}"
fi
if [[ "$1" == validation ]]; then
    exec python -m scripts.evaluate.unified_gate_validation --seed "${seeds[$SLURM_ARRAY_TASK_ID]}"
fi
if [[ "$1" == replay ]]; then
    exec python -m scripts.evaluate.unified_gate --seed "${seeds[$SLURM_ARRAY_TASK_ID]}" --device cpu
fi
case "$1" in
  clean|distractors) env=pusht; variant=$1 ;;
  motion) env=motion; variant=stats ;;
  fetch) env=fetch; variant=pickup ;;
  gate) env=gate; variant="${UNIFIED_GATE_VARIANT:-both}" ;;
  *) exit 2 ;;
esac
shift
exec python -m scripts.train_scorer.unified_retention "$env" "$variant" "${seeds[$SLURM_ARRAY_TASK_ID]}" "$@"
