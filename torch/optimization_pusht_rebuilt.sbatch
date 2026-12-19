#!/bin/bash
#SBATCH --job-name=ce-rebuilt-dp
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=00:18:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
base=optimization_pusht_rebuilt_20261212
exec python scripts/train_scorer/optimization_pusht.py --data-root "$BM_SCRATCH/pusht" \
    --work "$BM_SCRATCH/reproduction/pusht_feedback_20261211" \
    --artifacts "$BM_SCRATCH/reproduction/$base" --out "$BM_REPO/runs/$base" \
    --version v5c --seed 29 --actor 17 --objectives terminal --arms B3 B4
