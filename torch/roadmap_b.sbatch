#!/bin/bash
#SBATCH --job-name=roadmap-b
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} OPENBLAS_NUM_THREADS=1
study=optimization_h200_20261212
out="$BM_REPO/runs/$study"
versions=(v5b v5c)
seeds=(17 29 43)
i=${SLURM_ARRAY_TASK_ID:-0}
(( i >= 0 && i < 18 )) || exit 2
variant=${versions[(i/3)%2]}
seed=${seeds[i/6]}
actor=${seeds[i%3]}
args=(--data-root "$BM_SCRATCH/pusht" --work "$BM_SCRATCH/reproduction/pusht_feedback_20261211"
      --out "$out" --artifacts "$BM_SCRATCH/reproduction/$study" --version "$variant" --seed "$seed" --actor "$actor")
case $1 in
 prepare) exec python scripts/prepare_data/roadmap_b.py "${args[@]}" ;;
 learned)
    exec python scripts/aggregate_results/pusht_learned_comparison.py full \
        --reference "$out" --destination "$out/learned" ;;
 space)
    exec python scripts/aggregate_results/space_pusht.py --name all --readers 17 29 43 \
        --out "$BM_REPO/runs/space_pusht_20261212" --reference "$out" --destination "$out/space" ;;
 continuation)
    export CUDA_VISIBLE_DEVICES=""
    old=optimization_continue_20261212
    new=optimization_continue_h200_20261212
    key="$variant/reader_$seed/actor_$actor"
    dst="$BM_SCRATCH/reproduction/$new"
    mkdir -p "$dst/$key" "$BM_REPO/runs/$new/$key"
    for objective in terminal dense; do
        if [[ $i == 9 && $objective == terminal ]]; then continue; fi
        threads=6
        if [[ $i == 16 && $objective == dense ]]; then threads=2; fi
        (( SLURM_CPUS_PER_TASK >= threads )) || exit 2
        export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
        name="B0_more_$objective"
        cp -n "$BM_SCRATCH/reproduction/$old/$key/$name.pt" "$dst/$key/"
        cp -n "$BM_REPO/runs/$old/$key/$name.json" "$BM_REPO/runs/$new/$key/"
        cmp "$BM_REPO/runs/$old/$key/$name.json" "$BM_REPO/runs/$new/$key/$name.json"
        python scripts/train_scorer/optimization_pusht_continue.py --score-only \
            --data-root "$BM_SCRATCH/pusht" --work "$BM_SCRATCH/reproduction/pusht_feedback_20261211" \
            --version "$variant" --seed "$seed" --actor "$actor" --objective "$objective" \
            --base-artifacts "$BM_SCRATCH/reproduction/$study" --base-out "$out" \
            --artifacts "$dst" --out "$BM_REPO/runs/$new"
    done ;;
 ce-report)
    exec python scripts/aggregate_results/optimization_pusht_continue.py \
        --base-out "$out" --out "$BM_REPO/runs/optimization_continue_h200_20261212" \
        --stage cross --objective both --exception omit ;;
 fit|delay)
    test -s "$out/$variant/reader_$seed/actor_$actor/inputs.json"
    [[ $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) == *H200* ]] || exit 3
    if [[ $1 == fit ]]; then
        python scripts/train_scorer/optimization_pusht.py "${args[@]}"
        exec python scripts/train_scorer/optimization_pusht_compute.py "${args[@]}"
    fi
    exec python scripts/train_scorer/optimization_pusht_delay.py "${args[@]}" ;;
 nodes) export CUDA_VISIBLE_DEVICES=""
    exec python scripts/evaluate/optimization_pusht_nodes.py "${args[@]}" ;;
 delay-nodes) export CUDA_VISIBLE_DEVICES=""
    exec python scripts/evaluate/optimization_pusht_nodes.py "${args[@]}" --arms delay_increasing delay_shuffled ;;
 first)
    python scripts/aggregate_results/optimization_pusht.py --out "$out"
    python scripts/aggregate_results/optimization_pusht_detail.py --out "$out" --kind compute --first
    exec python scripts/aggregate_results/space_pusht.py --name first --readers 17 \
        --out "$BM_REPO/runs/space_pusht_20261212" --reference "$out" --destination "$out/space" ;;
 first-delay)
    exec python scripts/aggregate_results/optimization_pusht_detail.py --out "$out" --kind delay --first ;;
 report)
    python scripts/aggregate_results/optimization_pusht.py --out "$out" --full
    for kind in nodes compute delay delay-nodes; do
        python scripts/aggregate_results/optimization_pusht_detail.py --out "$out" --kind "$kind"
    done ;;
 *) exit 2 ;;
esac
