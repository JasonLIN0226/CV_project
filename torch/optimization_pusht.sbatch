#!/bin/bash
#SBATCH --job-name=mem-opt
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
versions=(v5b v5c)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
id=$((i%18))
study=optimization_pusht_20261212
args=(--data-root "$BM_SCRATCH/pusht" --work "$BM_SCRATCH/reproduction/pusht_feedback_20261211" --artifacts "$BM_SCRATCH/reproduction/$study" --out "$BM_REPO/runs/$study" --version "${versions[(id/3)%2]}" --seed "${seeds[id/6]}" --actor "${seeds[id%3]}")
case $1 in
 warm) exec python scripts/train_scorer/optimization_pusht_warm.py "${args[@]}" ;;
 objectives) exec python scripts/train_scorer/optimization_pusht_objectives.py "${args[@]}" "${@:2}" ;;
 check) exec python tests/pusht/test_optimization_pusht.py -v ;;
 credit-check) exec python tests/pusht/test_optimization_pusht_credit.py -v ;;
 delay-check) exec python tests/pusht/test_optimization_pusht_delay.py -v ;;
 delay-tables) exec python scripts/prepare_data/optimization_pusht_tables.py "${args[@]}" ;;
 delay-fit) exec python scripts/train_scorer/optimization_pusht_delay.py "${args[@]}" "${@:2}" ;;
 detail) exec python scripts/aggregate_results/optimization_pusht_detail.py --out "$BM_REPO/runs/$study" "${@:2}" ;;
 fit) exec python scripts/train_scorer/optimization_pusht.py "${args[@]}" "${@:2}" ;;
 nodes) exec python scripts/evaluate/optimization_pusht_nodes.py "${args[@]}" "${@:2}" ;;
 compute) exec python scripts/train_scorer/optimization_pusht_compute.py "${args[@]}" ;;
 intervene) exec python scripts/evaluate/optimization_pusht_survival.py "${args[@]}" "${@:2}" ;;
 report) exec python scripts/aggregate_results/optimization_pusht.py --out "$BM_REPO/runs/$study" "${@:2}" ;;
 survival-report) exec python scripts/aggregate_results/optimization_pusht_survival.py --out "$BM_REPO/runs/$study" "${@:2}" ;;
 *) exit 2 ;;
esac
