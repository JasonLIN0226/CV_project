#!/bin/bash
#SBATCH --job-name=a6-pack
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=runs/acquisition_sparse_20261214/pack-%A-%a.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
study="$BM_REPO/runs/acquisition_sparse_20261214"
if [ "$#" -gt 0 ]; then
    tasks=("$@")
else
    case "${SLURM_ARRAY_TASK_ID:?}" in
        0) tasks=(0 1 2 3 4 5);;
        1) tasks=(8 9 10 11 12);;
        2) tasks=(13 14 15 16 17);;
    esac
fi
seeds=(17 29 43)
arms=(mixed16 cold16 mixed4)
versions=(v5b v5c)
for i in "${tasks[@]}"; do
    dest="$study/${versions[i%2]}/${arms[i/6]}_${seeds[(i%6)/2]}.json"
    if [ -s "$dest" ]; then
        echo "Previously completed task $i"
        continue
    fi
    echo "Task $i on $SLURM_JOB_ID"
    python scripts/train_scorer/acquisition_sparse_run.py --work "$BM_SCRATCH/reproduction" \
        --out "$study" --task "$i" > "$study/fit-${SLURM_JOB_ID}-$i.log" 2>&1
    test -s "$dest"
done
