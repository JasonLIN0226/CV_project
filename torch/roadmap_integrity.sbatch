#!/bin/bash
#SBATCH --job-name=roadmap-inv
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:20:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
exec python scripts/aggregate_results/roadmap_integrity.py --root "$BM_REPO" "$@"
