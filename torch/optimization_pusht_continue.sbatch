#!/bin/bash
#SBATCH --job-name=mem-more
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:30:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
base=optimization_pusht_20261212
study=optimization_continue_20261212
if [[ $1 == rebuilt-* ]]; then
    [[ ${SLURM_ARRAY_TASK_ID:?} == 9 ]] || exit 2
    base=optimization_pusht_rebuilt_20261212
    study=optimization_continue_rebuilt_20261212
fi
reports=(--out "$BM_REPO/runs/$study" --base-out "$BM_REPO/runs/$base")
if [[ $1 == report ]]; then
    exec python scripts/aggregate_results/optimization_pusht_continue.py "${reports[@]}" "${@:2}"
fi
if [[ $1 == check ]]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    exec python tests/pusht/test_optimization_pusht_continue.py -v
fi
versions=(v5b v5c)
seeds=(17 29 43)
objectives=(terminal dense)
if [[ $1 == sources ]]; then
    for version in "${versions[@]}"; do
        for seed in "${seeds[@]}"; do
            for actor in "${seeds[@]}"; do
                key="$version/reader_$seed/actor_$actor"
                for arm in B3 B4; do
                    for objective in "${objectives[@]}"; do
                        name="${arm}_$objective"
                        test -s "$BM_REPO/runs/$base/$key/$name.json" || { echo "Missing receipt $key/$name"; exit 1; }
                        test -s "$BM_SCRATCH/reproduction/$base/$key/$name/epoch_30.pt" || { echo "Missing checkpoint $key/$name"; exit 1; }
                    done
                done
            done
        done
    done
    echo "Located all 72 epoch-30 DP checkpoints and receipts"
    exit 0
fi
i=${SLURM_ARRAY_TASK_ID:-0}
(( i >= 0 && i < 36 )) || exit 2
id=$((i%18))
threads=6
if (( i == 34 )); then
    threads=2
fi
(( threads <= SLURM_CPUS_PER_TASK )) || exit 2
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
args=("${reports[@]}" --data-root "$BM_SCRATCH/pusht"
      --work "$BM_SCRATCH/reproduction/pusht_feedback_20261211"
      --base-artifacts "$BM_SCRATCH/reproduction/$base" --artifacts "$BM_SCRATCH/reproduction/$study"
      --version "${versions[(id/3)%2]}" --seed "${seeds[id/6]}" --actor "${seeds[id%3]}"
      --objective "${objectives[i/18]}")
case $1 in
    fit) exec python scripts/train_scorer/optimization_pusht_continue.py "${args[@]}" ;;
    recover) exec python scripts/train_scorer/optimization_pusht_continue.py "${args[@]}" --recover "${SLURM_JOB_ID:?}" ;;
    rebuilt-fit) exec python scripts/train_scorer/optimization_pusht_continue.py "${args[@]}" --recover "${SLURM_JOB_ID:?}" --rebuild-pair ;;
    rebuilt-score) exec python scripts/train_scorer/optimization_pusht_continue.py "${args[@]}" --score-only ;;
    score) exec python scripts/train_scorer/optimization_pusht_continue.py "${args[@]}" --score-only ;;
    *) exit 2 ;;
esac
