#!/bin/bash
#SBATCH --job-name=pusht-cross
#SBATCH --cpus-per-task=6
#SBATCH --mem=18G
#SBATCH --time=01:00:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
study=optimization_crossover_20261212
idx=${SLURM_ARRAY_TASK_ID:-0}
threads=${SLURM_CPUS_PER_TASK:?}
if [[ $1 != gpu ]]; then export CUDA_VISIBLE_DEVICES=""; fi
if [[ $1 == ce ]]; then
    threads=6
    if (( idx == 34 )); then threads=2; fi
    (( threads <= SLURM_CPUS_PER_TASK )) || exit 2
fi
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
case $1 in
    report) exec python scripts/aggregate_results/optimization_pusht_crossover.py --out "$BM_REPO/runs/$study" "${@:2}" ;;
    repeat) exec python scripts/aggregate_results/optimization_pusht_crossover_repeat.py --out "$BM_REPO/runs/$study" ;;
    check) for test in tests/pusht/test_optimization_pusht_crossover*.py; do python "$test" -v; done; exit 0 ;;
esac
versions=(v5b v5c)
seeds=(17 29 43)
objectives=(terminal dense)
(( idx >= 0 && idx < 36 )) || exit 2
id=$((idx%18))
args=(--data-root "$BM_SCRATCH/pusht" --work "$BM_SCRATCH/reproduction/pusht_feedback_20261211"
      --artifacts "$BM_SCRATCH/reproduction/$study" --out "$BM_REPO/runs/$study"
      --version "${versions[(id/3)%2]}" --seed "${seeds[id/6]}" --actor "${seeds[id%3]}"
      --start "${objectives[(idx/18)%2]}")
case $1 in
    ce) (( idx < 36 )) || exit 2
        exec python scripts/train_scorer/optimization_pusht_crossover.py "${args[@]}" ;;
    gpu|pilot|score) (( idx < 18 )) || exit 2
        exec python scripts/train_scorer/optimization_pusht_crossover_dp.py "${args[@]}" --mode "$1" ;;
    *) exit 2 ;;
esac
