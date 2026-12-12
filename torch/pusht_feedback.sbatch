#!/bin/bash
#SBATCH --job-name=pusht-feedback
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
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
work="$BM_SCRATCH/reproduction/pusht_feedback_20261211"
out="$BM_REPO/runs/pusht_feedback_20261211"
versions=(v5c v5b)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
args=(--data-root "$BM_SCRATCH/pusht" --work "$work" --version "${versions[i / 3]}" --seed "${seeds[i % 3]}")
case $1 in
    check-dp) exec python tests/pusht/test_pusht_exact_dp.py -v ;;
    audit-dp) exec python scripts/evaluate/pusht_cue_credit.py "${args[@]}" --out "$BM_REPO/runs/pusht_exact_dp_all_clocks" "${@:2}" ;;
    survival) exec python scripts/evaluate/pusht_survival.py "${args[@]}" --out "$BM_REPO/runs/pusht_exact_dp_all_clocks" "${@:2}" ;;
    trace-dp) exec python scripts/evaluate/pusht_dp_trace.py "${args[@]}" --out "$BM_REPO/runs/pusht_exact_dp_all_clocks" "${@:2}" ;;
    exact) exec python scripts/train_scorer/pusht_exact_dp.py "${args[@]}" --out "$BM_REPO/runs/pusht_exact_dp_all_clocks" "${@:2}" ;;
    one-step) exec python scripts/train_scorer/pusht_all_clocks.py "${args[@]}" --out "$BM_REPO/runs/pusht_exact_dp_all_clocks" ;;
    score-dp) exec python scripts/evaluate/pusht_exact_dp.py "${args[@]}" --out "$BM_REPO/runs/pusht_exact_dp_all_clocks" "${@:2}" ;;
    gate) exec python scripts/train_scorer/pusht_clock_gate.py "${args[@]}" --out "$out" ;;
    pack) exec python scripts/prepare_data/pusht_feedback.py "${args[@]}" ;;
    tables|train|improve|evaluate|paired) exec python scripts/train_scorer/pusht_feedback.py "$1" "${args[@]}" --out "$out" "${@:2}" ;;
    *) exit 2 ;;
esac
